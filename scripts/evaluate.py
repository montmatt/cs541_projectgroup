"""Evaluate a checkpoint (conv autoencoder or ViTMAE decoder): test AUROC and catch/false-alarm
rates for normal test balls vs the same balls with synthetic defects; optionally save a
reconstruction grid.

uv run scripts/evaluate.py checkpoints/ae_z128.pt [--z 128] [--base 32] [--norm batch] [--act relu]
uv run scripts/evaluate.py checkpoints/best.pt --config scripts/autoencoder/best_config.json   # model flags from a config
The model flags must match how the checkpoint was trained (sweep runs: see the run's config).
uv run scripts/evaluate.py checkpoints/mae_vit_d8_pretrained.pt --mae [--eval-mask keep|hide]
uv run scripts/evaluate.py --mae                                  # original pretrained decoder, zero-shot
uv run scripts/evaluate.py <ckpt> [--mae] --web                   # real web test set instead
uv run scripts/evaluate.py <ckpt> [--mae] --preview mae_preview.png [--n 8]   # also save a grid
"""
import argparse
import json

import torch

from golf.metrics import evaluate, get_device, make_grid
from golf.model import AE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?", help="omit with --mae for the original pretrained decoder")
    p.add_argument("--mae", action="store_true", help="checkpoint is a ViTMAE decoder from train_mae.py")
    p.add_argument("--eval-mask", choices=["keep", "hide"], help="ViTMAE only: override the saved eval mask")
    p.add_argument("--z", type=int, default=128)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--norm", default="batch", choices=["batch", "none"])
    p.add_argument("--act", default="relu", choices=["relu", "leaky"])
    p.add_argument("--config", help="JSON with z/base/norm/act (e.g. scripts/autoencoder/best_config.json); overrides those flags")
    p.add_argument("--web", action="store_true", help="test on the real web test set instead of synthetic defects")
    p.add_argument("--preview", metavar="PNG", help="also save a grid: normal / recon / defective / recon")
    p.add_argument("--n", type=int, default=8, help="balls in the --preview grid")
    a = p.parse_args()
    if a.eval_mask and not a.mae:
        p.error("--eval-mask needs --mae")
    if not a.checkpoint and not a.mae:
        p.error("checkpoint is required (except with --mae)")
    if a.config:
        c = json.load(open(a.config))
        a.z, a.base, a.norm, a.act = c["z"], c["base"], c["norm"], c["act"]
    dev = get_device()
    if a.mae:
        from golf.vitmae import build, load_trained
        model = load_trained(a.checkpoint, a.eval_mask) if a.checkpoint else build(eval_mask=a.eval_mask or "keep")
    else:
        model = AE(a.z, a.base, a.norm, a.act)
        model.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))
    model.to(dev)
    evaluate(model, dev, a.web)
    if a.preview:
        make_grid(model, dev, a.n).save(a.preview)
        print(f"saved {a.preview}")


if __name__ == "__main__":
    main()
