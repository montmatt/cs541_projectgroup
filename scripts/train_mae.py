"""Finetune a decoder on top of the frozen pretrained ViTMAE-Large encoder (scripts/vitmae.py),
then evaluate normal vs synthetic-defect test balls with MSE and SSIM scores.

Loss: MSE in ImageNet-normalized pixel space over masked patches ∩ ball pixels (MAE's loss, minus
the background). Early stopping on the same loss over val with fixed masks. The best decoder is
saved to checkpoints/mae_<decoder>_d<depth>_<init>.pt (decoder weights + config only).

uv run scripts/train_mae.py --decoder vit --init pretrained     # original decoder, finetuned
uv run scripts/train_mae.py --decoder vit --zero-shot           # original decoder, no training
uv run scripts/train_mae.py --decoder vit --depth 2             # first 2 pretrained blocks
uv run scripts/train_mae.py --decoder causal --init random      # prefix-causal, from scratch
uv run scripts/train_mae.py --decoder upconv --init random
"""
import argparse
import time

import torch
from torch.utils.data import DataLoader

from common import ROOT
from evaluate import evaluate, get_device
from golf_dataset import golf_balls, loader
from vitmae import build, save_decoder


@torch.no_grad()
def val_loss(model, ds, dev):
    """Masked-patch loss over val with the same masks every call (seeded CPU generator)."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    total = n = 0
    for x, m in DataLoader(ds, 64):
        total += model.train_loss(x.to(dev), m.to(dev), g).item() * len(x)
        n += len(x)
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decoder", default="vit", choices=["vit", "causal", "upconv"])
    p.add_argument("--depth", type=int, default=8, help="transformer decoder blocks (vit/causal)")
    p.add_argument("--init", default="pretrained", choices=["pretrained", "random"])
    p.add_argument("--zero-shot", action="store_true", help="evaluate the pretrained decoder without training")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--eval-mask", default="keep", choices=["keep", "hide"],
                   help="keep: each eval pass keeps 1/4 visible (as in training); hide: hides 1/4")
    a = p.parse_args()
    if a.decoder == "upconv":
        a.init = "random"

    torch.manual_seed(0)
    dev = get_device()
    model = build(a.decoder, a.depth, a.init, a.mask_ratio, a.eval_mask).to(dev)
    n_params = sum(q.numel() for q in model.decoder.parameters() if q.requires_grad)
    print(f"device {dev}; decoder {a.decoder} depth {a.depth} init {a.init}: {n_params / 1e6:.1f}M trainable")
    if a.zero_shot:
        evaluate(model, dev)
        return

    name = f"mae_{a.decoder}_d{a.depth}_{a.init}" if a.decoder != "upconv" else "mae_upconv"
    ckpt = ROOT / "checkpoints" / f"{name}.pt"
    config = dict(decoder=a.decoder, depth=a.depth, init=a.init, mask_ratio=a.mask_ratio, eval_mask=a.eval_mask)
    opt = torch.optim.AdamW(model.decoder.parameters(), a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    train, val = loader("train", a.batch_size), golf_balls("val")

    best, stale = val_loss(model, val, dev), 0
    print(f"epoch   0  val {best:.4f}")
    save_decoder(model, ckpt, **config)
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = n = 0
        t0 = time.time()
        for x, m in train:
            loss = model.train_loss(x.to(dev), m.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(x), n + len(x)
        v = val_loss(model, val, dev)
        print(f"epoch {epoch:3d}  train {total / n:.4f}  val {v:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if v < best:
            best, stale = v, 0
            save_decoder(model, ckpt, **config)
        elif (stale := stale + 1) >= a.patience:
            break

    model.decoder.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)["state"])
    print(f"\nsaved {ckpt.relative_to(ROOT)}  (best val {best:.4f})")
    evaluate(model, dev)


if __name__ == "__main__":
    main()
