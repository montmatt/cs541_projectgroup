"""ViT-MAE base: Meta's pretrained encoder, frozen; only the decoder is trained on normal golf balls.

  - model: models_mae.mae_vit_base_patch16 (ViT-B/16, 224x224, RGB; decoder 512d x 8), unmodified
  - init: Meta's released encoder+decoder weights (mae_visualize_vit_base.pth);
    --random-decoder keeps the pretrained encoder but starts the decoder from random init
  - frozen: patch embed, cls token, encoder blocks and norm. Trained: decoder_* and mask_token
  - data: cleaned crops with golf_dataset's augmentation (flips + brightness), resized to 224,
    repeated to 3 channels, ImageNet-normalized
  - loss: MAE's masked-patch MSE, counted only on ball pixels
  - optim: AdamW(betas=(0.9, 0.95)), fixed lr, early stopping on val loss with fixed masks

Saves the full model to checkpoints/vitmae-base-decoder[-random]/best.pth, for eval_vitmae.py.

uv run scripts/train_vitmae_base.py [--epochs 40] [--random-decoder]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

import models_mae
from common import ROOT
from eval_vitmae import MEAN, STD
from golf_dataset import golf_balls, loader
from train_vitmae import fixed_rng

CKPT_URL = "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth"


def is_decoder(name):
    return name.startswith("decoder_") or name == "mask_token"


def build_model(random_decoder=False):
    model = models_mae.mae_vit_base_patch16()
    ck = ROOT / "checkpoints" / "mae_visualize_vit_base.pth"
    if not ck.exists():
        ck.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(CKPT_URL, str(ck))
    sd = torch.load(ck, map_location="cpu", weights_only=True)["model"]
    if random_decoder:
        own = model.state_dict()
        sd = {k: own[k] if is_decoder(k) else v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    for name, q in model.named_parameters():  # the decoder's sin-cos pos_embed stays fixed, as in MAE
        q.requires_grad_(is_decoder(name) and name != "decoder_pos_embed")
    return model


def preprocess(x):
    """[N,1,128,128] in [0,1] -> [N,3,224,224] ImageNet-normalized (same as eval_vitmae.Reconstructor)."""
    x = F.interpolate(x, 224, mode="bicubic", align_corners=False).clamp(0, 1).expand(-1, 3, -1, -1)
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std


def forward(model, img, mask_ratio):
    with torch.no_grad():
        latent, mask, restore = model.forward_encoder(img, mask_ratio)
    return model.forward_decoder(latent, restore), mask


def ball_loss(model, x, ball, mask_ratio):
    img = preprocess(x)
    pred, mask = forward(model, img, mask_ratio)
    ball = F.interpolate(ball, 224, mode="nearest").expand(-1, 3, -1, -1)
    w = model.patchify(ball) * mask[..., None]  # inside the ball AND in a masked patch
    return ((pred - model.patchify(img)) ** 2 * w).sum() / w.sum().clamp(min=1)


@torch.no_grad()
def val_loss(model, ds, dev, mask_ratio):
    model.eval()
    total = n = 0
    with fixed_rng(dev):
        for x, ball in DataLoader(ds, 64):
            total += ball_loss(model, x.to(dev), ball.to(dev), mask_ratio).item() * len(x)
            n += len(x)
    return total / n


@torch.no_grad()
def save_grid(model, ds, dev, mask_ratio, path, k=8):
    """Rows: original / visible patches / reconstruction (visible patches + predicted ones)."""
    model.eval()
    x, ball = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in range(k))))
    with fixed_rng(dev):
        img = preprocess(x)
        pred, mask = forward(model, img, mask_ratio)
    m = model.unpatchify(mask[..., None].expand_as(pred))  # 1 = masked
    ball = F.interpolate(ball, 224, mode="nearest")[:, 0]
    to_gray = lambda t: ((t * torch.tensor(STD, device=t.device).view(1, 3, 1, 1)
                          + torch.tensor(MEAN, device=t.device).view(1, 3, 1, 1)).mean(1).clamp(0, 1))
    recon = img * (1 - m) + model.unpatchify(pred) * m
    rows = [to_gray(img), to_gray(img) * (1 - m[:, 0]), to_gray(recon) * ball]
    rows = [torch.cat(list(r), dim=1) for r in rows]
    Image.fromarray((torch.cat(rows).cpu().numpy() * 255).astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--random-decoder", action="store_true", help="train the decoder from random init")
    p.add_argument("--out", help="folder under checkpoints/ (default vitmae-base-decoder[-random])")
    a = p.parse_args()

    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "checkpoints" / (a.out or "vitmae-base-decoder" + ("-random" if a.random_decoder else ""))
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(a.random_decoder).to(dev)
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not is_decoder(k)}
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    train, val = loader("train", a.batch_size), golf_balls("val")
    print(f"device {dev}  train {len(train.dataset)}  val {len(val)}  trainable {sum(q.numel() for q in params) / 1e6:.1f}M"
          f"  frozen {sum(v.numel() for v in frozen.values()) / 1e6:.1f}M", flush=True)

    def save(epoch):
        torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(a)}, out / "best.pth")

    best, stale = val_loss(model, val, dev, a.mask_ratio), 0
    print(f"epoch   0  val {best:.5f}", flush=True)
    save(0)
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = n = 0
        t0 = time.time()
        for x, ball in train:
            loss = ball_loss(model, x.to(dev), ball.to(dev), a.mask_ratio)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(x), n + len(x)
        v = val_loss(model, val, dev, a.mask_ratio)
        print(f"epoch {epoch:3d}  train {total / n:.5f}  val {v:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        if epoch % 10 == 0:
            save_grid(model, val, dev, a.mask_ratio, out / f"recon_e{epoch:03d}.png")
        if v < best:
            best, stale = v, 0
            save(epoch)
        elif (stale := stale + 1) >= a.patience:
            print("early stop")
            break

    model.load_state_dict(torch.load(out / "best.pth", map_location=dev, weights_only=True)["model"])
    now = model.state_dict()
    assert all(torch.equal(v, now[k]) for k, v in frozen.items()), "encoder changed"
    save_grid(model, val, dev, a.mask_ratio, out / "recon_best.png")
    print(f"encoder unchanged  best val {best:.5f}  saved {(out / 'best.pth').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
