"""Train Meta's MAE (golf/models_mae.py, unchanged except that it accepts 1-channel images) from scratch
on normal golf balls.

The loss is MSE on the masked patches, counted only inside the ball; the black background is ignored.
The model with the best validation loss is saved to checkpoints/, with a reconstruction grid every 10
epochs.

uv run scripts/vitmae/train_vitmae.py --overfit     # sanity check on one batch: the loss should drop to ~0
uv run scripts/vitmae/train_vitmae.py [--epochs 200] [--mask-ratio 0.75]
"""
import argparse
import math

import numpy as np
import torch
from PIL import Image

from golf.common import ROOT
from golf.dataset import golf_balls, loader
from golf.models_mae import MaskedAutoencoderViT
from golf.sized_eval import fixed_rng


def build_model():
    return MaskedAutoencoderViT(img_size=128, patch_size=8, in_chans=1,
                                embed_dim=512, depth=10, num_heads=8,
                                decoder_embed_dim=224, decoder_depth=2, decoder_num_heads=4)


def ball_loss(model, x, ball, mask_ratio):
    """MSE on the masked patches, over ball pixels only. Returns (loss, pred, patch_mask)."""
    _, pred, mask = model(x, mask_ratio)            # ignore Meta's loss; we recompute it below
    err = (pred - model.patchify(x)) ** 2           # [N, L, p*p]
    w = model.patchify(ball) * mask[..., None]      # only pixels that are inside the ball and in a masked patch
    return (err * w).sum() / w.sum().clamp(min=1), pred, mask


@torch.no_grad()
def evaluate(model, ds, dev, mask_ratio):
    model.eval()
    total = n = 0
    with fixed_rng(dev):  # same masks every time, so val loss can be compared across epochs
        for x, ball in torch.utils.data.DataLoader(ds, 64):
            x, ball = x.to(dev), ball.to(dev)
            total += ball_loss(model, x, ball, mask_ratio)[0].item() * len(x)
            n += len(x)
    return total / n


@torch.no_grad()
def save_grid(model, ds, dev, mask_ratio, path, k=8):
    """Save a picture with three rows: the original balls, the patches the model could see, and the
    reconstruction (the visible patches plus the predicted ones)."""
    model.eval()
    x, ball = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in range(k))))
    with fixed_rng(dev):
        _, pred, mask = model(x, mask_ratio)
    m = model.unpatchify(mask[..., None].expand_as(pred))  # 1 = masked
    visible = x * (1 - m)
    recon = (visible + model.unpatchify(pred).clamp(0, 1) * m) * ball  # the background is never trained
    rows = [torch.cat(list(r[:, 0]), dim=1) for r in (x, visible, recon)]
    Image.fromarray((torch.cat(rows).cpu().numpy() * 255).astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--warmup", type=int, default=10, help="warmup epochs")
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--patience", type=int, default=30, help="stop after this many evals without val improvement")
    p.add_argument("--overfit", action="store_true", help="train on one batch only (sanity check)")
    a = p.parse_args()

    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "checkpoints"
    out.mkdir(exist_ok=True)
    print(f"device {dev}")

    model = build_model().to(dev)
    print(f"params {sum(q.numel() for q in model.parameters() if q.requires_grad) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.95), weight_decay=0.05)

    if a.overfit:
        x, ball = next(iter(loader("train")))
        x, ball = x.to(dev), ball.to(dev)
        model.train()
        for step in range(1, 501):
            torch.manual_seed(0)  # fix the mask too, so this only tests whether it can memorize
            loss = ball_loss(model, x, ball, a.mask_ratio)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 50 == 0:
                print(f"step {step:4d}  loss {loss.item():.5f}", flush=True)
        return

    train, val = loader("train"), golf_balls("val")
    steps = a.epochs * len(train)
    warm = a.warmup * len(train)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))

    best, stale = float("inf"), 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = n = 0
        for x, ball in train:
            x, ball = x.to(dev), ball.to(dev)
            loss = ball_loss(model, x, ball, a.mask_ratio)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item() * len(x), n + len(x)
        v = evaluate(model, val, dev, a.mask_ratio)
        print(f"epoch {epoch:3d}  train {total / n:.5f}  val {v:.5f}  lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if epoch % 10 == 0:
            save_grid(model, val, dev, a.mask_ratio, out / f"vitmae_recon_e{epoch:03d}.png")
        if v < best:
            best, stale = v, 0
            torch.save(model.state_dict(), out / "vitmae.pt")
        elif (stale := stale + 1) >= a.patience:
            print("early stop")
            break

    model.load_state_dict(torch.load(out / "vitmae.pt", map_location=dev))
    save_grid(model, val, dev, a.mask_ratio, out / "vitmae_recon_best.png")
    print(f"best val {best:.5f}  saved checkpoints/vitmae.pt")


if __name__ == "__main__":
    main()
