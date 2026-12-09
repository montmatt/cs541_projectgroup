"""Score the chosen reconstruction models on the real web test set, plus the val split (for
thresholds) and the synthetic test set (for reference). Writes one CSV per model to
results/web_test/<model>.csv (one row per ball: split, defect, file, the 4 metrics.NAMES scores);
scripts/web_test/tables.py turns them into the comparison tables.

uv run scripts/web_test/score_models.py [--only small-ae vitmae-zero-shot ...]
uv run scripts/web_test/score_models.py --grid   # all pulled ViTMAE decoders -> results/web_test/grid/ (tables.py --dir results/web_test/grid)
ViTMAE decoders come from checkpoints/ (uv run scripts/vitmae/hf_checkpoints.py pull --pattern "*d8_pretrained_ep100.pt").
"""
import argparse
import csv
import json

import torch
import torch.nn.functional as F

from golf.common import ROOT
from golf.dataset import Defective, golf_balls, web_test
from golf.metrics import NAMES, get_device, scores
from golf.model import AE

OUT = ROOT / "results" / "web_test"
CK = ROOT / "checkpoints"


def small_ae(trained=True):
    c = json.load(open(ROOT / "scripts" / "autoencoder" / "best_config.json"))
    torch.manual_seed(0)  # untrained: a fixed random init
    model = AE(c["z"], c["base"], c["norm"], c["act"])
    if trained:
        model.load_state_dict(torch.load(CK / "best.pt", map_location="cpu"))
    return model


def mae(ckpt=None):
    from golf.vitmae import build, load_trained
    return load_trained(CK / ckpt) if ckpt else build(eval_mask="keep")


def image_stats(x, m):
    """No model: [darkness, std, laplacian energy] of the ball pixels, the trivial baselines."""
    area = m.sum((1, 2, 3))
    mu = (x * m).sum((1, 2, 3)) / area
    sd = (((x - mu[:, None, None, None]) ** 2 * m).sum((1, 2, 3)) / area).sqrt()
    lap = F.conv2d(x, torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device=x.device)[None, None], padding=1)
    inner = F.avg_pool2d(m, 3, 1, 1).eq(1).float()  # skip the rim, where the mask edge is a step
    return [1 - mu, sd, (lap ** 2 * inner).sum((1, 2, 3)) / inner.sum((1, 2, 3))]


STATS = ("darkness", "std", "laplacian energy")


# chosen before looking at web results: one model per approach (paper Table 2) + controls
MODELS = {
    "small-ae": small_ae,                                       # sweep best (scripts/autoencoder/best_config.json)
    "untrained-ae": lambda: small_ae(trained=False),            # floor: same architecture, random weights
    "vitmae-zero-shot": mae,                                    # released decoder, no golf training
    "vitmae-causal-d8": lambda: mae("mae_causal_d8_pretrained_ep100.pt"),  # paper's "ViTMAE best"
    "vitmae-vit-d8": lambda: mae("mae_vit_d8_pretrained_ep100.pt"),        # lowest val loss
    "image-stats": None,                                        # no model: plain image statistics
}


def grid():
    """Every ViTMAE grid decoder in checkpoints/ (hf_checkpoints.py pull) + the causal zero-shot row."""
    from golf.vitmae import build
    g = {f"grid/{p.stem}": (lambda p=p: mae(p.name)) for p in sorted(CK.glob("mae_*.pt"))}
    g["grid/zero-shot-causal"] = lambda: build("causal", eval_mask="keep")
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", choices=MODELS)
    p.add_argument("--grid", action="store_true", help="score the whole ViTMAE grid into results/web_test/grid/")
    a = p.parse_args()
    if a.grid:
        MODELS.clear()
        MODELS.update(grid())
        (OUT / "grid").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    val, test, web = golf_balls("val"), golf_balls("test"), web_test()
    sets = [("val", val, [False] * len(val), [""] * len(val)),
            ("test", test, [False] * len(test), [""] * len(test)),
            ("test-defective", Defective(test), [True] * len(test), [""] * len(test)),
            ("web", web, web.defect.tolist(), web.files)]
    for name in a.only or MODELS:
        model = MODELS[name]() if MODELS[name] else None
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "defect", "file", *(NAMES if model else STATS)])
            for split, ds, defect, files in sets:
                if model:
                    s = scores(model.to(dev), ds, dev)
                else:
                    x, m = (torch.stack(t) for t in zip(*(ds[i] for i in range(len(ds)))))
                    s = image_stats(x, m)
                w.writerows([split, d, fn, *(f"{t[i].item():.6g}" for t in s)] for i, (d, fn) in enumerate(zip(defect, files)))
        print(f"wrote {(OUT / f'{name}.csv').relative_to(ROOT)}", flush=True)
        del model


if __name__ == "__main__":
    main()
