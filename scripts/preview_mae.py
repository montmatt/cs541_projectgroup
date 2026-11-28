"""Save a grid of ViTMAE reconstructions. Rows: normal test balls / their reconstructions /
the same balls with synthetic defects / their reconstructions.

uv run scripts/preview_mae.py                                   # pretrained decoder, zero-shot
uv run scripts/preview_mae.py --ckpt checkpoints/mae_vit_d8_pretrained.pt [--n 8] [--out mae_preview.png]
"""
import argparse

import numpy as np
import torch
from PIL import Image

from evaluate import get_device
from golf_dataset import Defective, golf_balls


@torch.no_grad()
def make_grid(model, dev, n=8):
    """PIL image of n test balls spread across the split (also logged to wandb by train_mae.py)."""
    model.eval()
    test = golf_balls("test")
    idx = np.linspace(0, len(test) - 1, n).astype(int).tolist()
    rows = []
    for ds in (test, Defective(test)):
        x, m = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in idx)))
        r = model(x) * m
        rows += [torch.cat(list(t[:, 0]), 1) for t in (x, r)]
    return Image.fromarray((torch.cat(rows).cpu().numpy() * 255).astype("uint8"))


if __name__ == "__main__":
    from vitmae import build, load_trained

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", help="decoder saved by train_mae.py (default: original pretrained decoder)")
    p.add_argument("--eval-mask", choices=["keep", "hide"])
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", default="mae_preview.png")
    a = p.parse_args()

    dev = get_device()
    model = load_trained(a.ckpt, a.eval_mask) if a.ckpt else build(eval_mask=a.eval_mask or "keep")
    make_grid(model.to(dev), dev, a.n).save(a.out)
    print(f"saved {a.out}")
