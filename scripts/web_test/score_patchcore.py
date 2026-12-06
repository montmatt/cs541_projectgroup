"""PatchCore (anomalib 2.8.0, the team's settings: wide_resnet50_2 layer2+layer3, 256x256 input,
9 neighbours, 1% coreset) scored like score_models.py -> results/web_test/patchcore.csv.

Same model and scoring as anomalib, but the memory bank is built in a streaming way so it fits in
8 GB: anomalib stores every train patch embedding (2088 balls x 1024 patches x 1536, ~13 GB fp32)
before its k-center-greedy coreset. Here pass 1 keeps only their sparse random projection
(anomalib's SparseRandomProjection, eps 0.9 -> 359 dims, fp16), runs the same greedy selection on it
(squared distances via ||f||^2 - 2 f.c + ||c||^2, no full-size temporaries), and pass 2 recomputes
the full embeddings of just the selected patches. Scores: "patchcore" = anomalib's ball score;
"map mean" / "map peak" = its anomaly map resized to the crop, ball mean / max of the 9x9-blurred map.

anomalib is not a project dependency (it pins heavy extras), so run it in a throwaway env:
uv run --with anomalib==2.8.0 --with timm --with torchvision scripts/web_test/score_patchcore.py [--coreset 0.01]
"""
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
from anomalib.models.components.dimensionality_reduction import SparseRandomProjection
from anomalib.models.image.patchcore.lightning_model import Patchcore
from torch.utils.data import DataLoader

from golf.common import ROOT
from golf.dataset import Defective, golf_balls, web_test
from golf.metrics import get_device

NAMES = ("patchcore", "map mean", "map peak")
OUT = ROOT / "results" / "web_test"


@torch.no_grad()
def embed(model, transform, x):
    """[N,1,128,128] crops -> patch embeddings [N*P, 1536] (anomalib's training-mode forward)."""
    e = model(transform(x.expand(-1, 3, -1, -1)))
    model.embedding_store.clear()
    return e


@torch.no_grad()
def build_bank(model, transform, ds, dev, ratio, batch=16):
    model.train()
    proj = SparseRandomProjection(eps=0.9)
    f, n, at = None, None, 0
    for x, _ in DataLoader(ds, batch):
        e = embed(model, transform, x.to(dev))
        if f is None:  # every image gives the same number of patches
            n = len(ds) * len(e) // len(x)
            proj.n_components = proj._johnson_lindenstrauss_min_dim(n, 0.9)
            proj.sparse_random_matrix = proj._sparse_random_matrix(e.shape[1]).to(dev)
            f = torch.empty(n, int(proj.n_components), dtype=torch.half, device=dev)  # preallocated: no copies
        f[at:at + len(e)] = proj.transform(e).half()
        at += len(e)
    sq = torch.cat([(c.float() ** 2).sum(1) for c in f.split(65536)])
    k = int(len(f) * ratio)
    print(f"{len(f):,} patches -> {proj.n_components} dims, selecting {k:,}", flush=True)
    idx = torch.randint(len(f), (1,), device=dev).squeeze()
    sel, mind = [idx], None
    t = time.time()
    for i in range(k - 1):  # anomalib KCenterGreedy.select_coreset_idxs, distances squared
        c = f[idx]
        d = sq - 2 * (f @ c).float() + sq[idx]
        mind = d if mind is None else torch.minimum(mind, d)
        mind[idx] = -torch.inf
        idx = mind.argmax()
        sel.append(idx)
        if i % 5000 == 0:
            print(f"  {i:,}/{k:,} ({time.time() - t:.0f}s)", flush=True)
    sel = torch.stack(sel).cpu()
    del f, sq, mind
    per = n // len(ds)
    bank = torch.empty(len(sel), proj.sparse_random_matrix.shape[1], device=dev)
    order = sel.argsort()
    img_of = sel[order] // per
    start = 0
    for b, (x, _) in enumerate(DataLoader(ds, batch)):  # pass 2: full embeddings of the selected patches
        lo, hi = b * batch, b * batch + len(x)
        end = start + int(((img_of >= lo) & (img_of < hi)).sum())
        if end > start:
            e = embed(model, transform, x.to(dev))
            bank[order[start:end].to(dev)] = e[(sel[order[start:end]] - lo * per).to(dev)]
        start = end
    return bank


@torch.no_grad()
def scores(model, transform, ds, dev):
    model.eval()
    out = [[] for _ in NAMES]
    for x, m in DataLoader(ds, 16):
        x, m = x.to(dev), m.to(dev)
        r = model(transform(x.expand(-1, 3, -1, -1)))
        a = F.interpolate(r.anomaly_map.float(), x.shape[-2:], mode="bilinear", antialias=True) * m
        out[0].append(r.pred_score.float().flatten().cpu())
        out[1].append((a.sum((1, 2, 3)) / m.sum((1, 2, 3))).cpu())
        out[2].append(F.avg_pool2d(a, 9, 1, 4).amax((1, 2, 3)).cpu())
    return [torch.cat(o) for o in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coreset", type=float, default=0.01)
    p.add_argument("--name", default="patchcore")
    a = p.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = get_device()
    pc = Patchcore(coreset_sampling_ratio=a.coreset, num_neighbors=9,
                   pre_processor=Patchcore.configure_pre_processor(image_size=(256, 256)),
                   post_processor=False, evaluator=False, visualizer=False)
    model, transform = pc.model.to(dev), pc.pre_processor.transform
    t = time.time()
    model.memory_bank = build_bank(model, transform, golf_balls("train"), dev, a.coreset)
    print(f"bank {tuple(model.memory_bank.shape)} in {time.time() - t:.0f}s", flush=True)
    torch.save(model.memory_bank.half().cpu(), ROOT / "checkpoints" / f"{a.name}_bank.pt")

    val, test, web = golf_balls("val"), golf_balls("test"), web_test()
    sets = [("val", val, [False] * len(val), [""] * len(val)),
            ("test", test, [False] * len(test), [""] * len(test)),
            ("test-defective", Defective(test), [True] * len(test), [""] * len(test)),
            ("web", web, web.defect.tolist(), web.files)]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{a.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "defect", "file", *NAMES])
        for split, ds, defect, files in sets:
            s = scores(model, transform, ds, dev)
            w.writerows([split, d, fn, *(f"{t[i].item():.6g}" for t in s)] for i, (d, fn) in enumerate(zip(defect, files)))
    print(f"wrote {(OUT / f'{a.name}.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
