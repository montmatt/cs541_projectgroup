"""Evaluate an autoencoder on normal test balls vs the same balls with synthetic defects.

uv run scripts/evaluate.py checkpoints/ae_z128.pt [--z 128] [--base 32] [--norm batch] [--act relu]
uv run scripts/evaluate.py checkpoints/best.pt --config configs/best.json   # model flags from a config
The model flags must match how the checkpoint was trained (sweep runs: see the run's config).
uv run scripts/evaluate.py checkpoints/mae_vit_d8_pretrained.pt --mae [--eval-mask keep|hide]
Reports MSE and SSIM (1 - SSIM) scores, each as a ball mean and a blurred-map peak.
"""
import argparse
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from golf_dataset import Defective, golf_balls
from model import AE


def score(x, y, m):
    """Per-image MSE over ball pixels only (normalized by ball area)."""
    return ((x - y) ** 2 * m).sum((1, 2, 3)) / m.sum((1, 2, 3))


def ssim_map(x, y, size=11, sigma=1.5):
    """Per-pixel SSIM of [N,1,H,W] images in [0,1] (Gaussian window, standard C1/C2)."""
    g = torch.exp(-(torch.arange(size, device=x.device) - size // 2) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).view(1, 1, size, size)
    blur = lambda t: F.conv2d(t, w, padding=size // 2)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))


NAMES = ("mse mean", "mse peak", "ssim mean", "ssim peak")


@torch.no_grad()
def scores(model, ds, dev):
    """Per-image scores, in NAMES order. For MSE and for SSIM dissimilarity (1 - SSIM):
    mean = masked mean over the ball; peak = max of the 9x9-blurred error map, which catches small
    defects (thin scratches) that the mean dilutes. Reconstructions are masked to the ball first
    so SSIM windows at the rim compare like with like."""
    model.eval()
    out = [[] for _ in NAMES]
    for x, m in DataLoader(ds, 64):
        x, m = x.to(dev), m.to(dev)
        r = model(x) * m
        area = m.sum((1, 2, 3))
        for i, e in enumerate(((r - x) ** 2 * m, (1 - ssim_map(r, x)) * m)):
            out[2 * i].append((e.sum((1, 2, 3)) / area).cpu())
            out[2 * i + 1].append(F.avg_pool2d(e, 9, 1, 4).amax((1, 2, 3)).cpu())
    return [torch.cat(o) for o in out]


def auroc(normal, defect):
    """P(a defective ball scores higher than a normal one); ties count half."""
    d = defect[:, None] - normal[None]
    return ((d > 0).float() + 0.5 * (d == 0).float()).mean().item()


def evaluate(model, dev):
    """Print test AUROC and detection rates; thresholds come from the (all-normal) val split.
    Returns them as {"<score>/auroc", "/threshold", "/caught", "/flagged"} for logging."""
    val, test = golf_balls("val"), golf_balls("test")
    sv, s0, s1 = scores(model, val, dev), scores(model, test, dev), scores(model, Defective(test), dev)
    out = {}
    for i, name in enumerate(NAMES):
        thr = sv[i].quantile(0.95).item()  # targets a 5% false-alarm rate
        r = {"auroc": auroc(s0[i], s1[i]), "threshold": thr,
             "caught": (s1[i] > thr).float().mean().item(), "flagged": (s0[i] > thr).float().mean().item()}
        print(f"{name:9s}: test AUROC {r['auroc']:.3f}  |  threshold {thr:.5f}: "
              f"defects caught {r['caught']:.2f}, normals flagged {r['flagged']:.2f}")
        out.update({f"{name}/{k}": v for k, v in r.items()})
    return out


def get_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--mae", action="store_true", help="checkpoint is a ViTMAE decoder from train_mae.py")
    p.add_argument("--eval-mask", choices=["keep", "hide"], help="ViTMAE only: override the saved eval mask")
    p.add_argument("--z", type=int, default=128)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--norm", default="batch", choices=["batch", "none"])
    p.add_argument("--act", default="relu", choices=["relu", "leaky"])
    p.add_argument("--config", help="JSON with z/base/norm/act (e.g. configs/best.json); overrides those flags")
    a = p.parse_args()
    if a.eval_mask and not a.mae:
        p.error("--eval-mask needs --mae")
    if a.config:
        c = json.load(open(a.config))
        a.z, a.base, a.norm, a.act = c["z"], c["base"], c["norm"], c["act"]
    dev = get_device()
    if a.mae:
        from vitmae import load_trained
        model = load_trained(a.checkpoint, a.eval_mask).to(dev)
    else:
        model = AE(a.z, a.base, a.norm, a.act).to(dev)
        model.load_state_dict(torch.load(a.checkpoint, map_location=dev))
    evaluate(model, dev)
