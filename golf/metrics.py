"""Anomaly scores and evaluation: normal test balls vs the same balls with synthetic defects
(`Defective`). Reports MSE and SSIM (1 - SSIM) scores, each as a ball mean and a blurred-map peak.
CLI: scripts/evaluate.py.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from golf.dataset import Defective, golf_balls, web_test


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


def evaluate(model, dev, web=False):
    """Print test AUROC and detection rates; thresholds come from the (all-normal) val split.
    Test set: normal test balls vs their synthetic Defective copies, or with web=True the real
    web test set (its normal vs defective balls).
    Returns them as {"<score>/auroc", "/threshold", "/caught", "/flagged"} for logging."""
    sv = scores(model, golf_balls("val"), dev)
    if web:
        ds = web_test()
        s = scores(model, ds, dev)
        s0, s1 = [t[~ds.defect] for t in s], [t[ds.defect] for t in s]
    else:
        test = golf_balls("test")
        s0, s1 = scores(model, test, dev), scores(model, Defective(test), dev)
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


@torch.no_grad()
def make_grid(model=None, dev="cpu", n=8):
    """PIL grid of n test balls spread across the split. Rows: normal balls, [reconstructions],
    the same balls with synthetic defects, [reconstructions]; reconstructions only with a model."""
    if model is not None:
        model.eval()
    test = golf_balls("test")
    idx = np.linspace(0, len(test) - 1, n).astype(int).tolist()
    rows = []
    for ds in (test, Defective(test)):
        x, m = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in idx)))
        for t in (x,) if model is None else (x, model(x) * m):
            rows.append(torch.cat(list(t[:, 0]), 1))
    return Image.fromarray((torch.cat(rows).cpu().numpy() * 255).astype("uint8"))
