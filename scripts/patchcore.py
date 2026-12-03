"""PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022) on golf balls,
run through anomalib 2.8.0's Patchcore:
https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html

The flow is anomalib's Lightning Patchcore, step by step, minus the Lightning trainer:
  1. Patchcore(...) builds the model (wide_resnet50_2, layer2 + layer3, 10% coreset, 9 neighbours) and its
     pre-processor (resize to 256x256 + ImageNet normalization, no centre crop)
  2. training_step, for every batch of normal train balls: model(image) in train mode stores the patch embeddings
  3. fit(): model.subsample_embedding -> k-center-greedy coreset = the memory bank
  4. validation_step: model(image) in eval mode -> ball score (reweighted max patch distance) + anomaly map
Nothing is trained (anomalib: no optimizer, one epoch).

Ours:
  - the grey crops are repeated to the 3 channels the ImageNet backbone expects, before the pre-processor
  - evaluation: the team's protocol (as eval_vitmae.py) instead of anomalib's Evaluator: threshold = 95th
    percentile of normal val scores, heavy damage (golf_dataset.Defective, scuff noise seeded), defect sizes 1-5
  - scores: "patchcore" = anomalib's ball score; "patchcore map mean" = its anomaly map, resized to the
    128x128 crop and averaged over the ball
  - numpy is seeded too: anomalib's coreset projection draws from it, so otherwise every run differs

GPU memory: step 2 keeps every train patch on the GPU (2088 balls x 1024 patches x 1536 numbers) and step 3
stacks them into a second copy, so the peak is about 2x the store:
  float32, 256 (anomalib default) ~26 GB    float16, 256 ~13 GB    float16, --image-size 224 ~10 GB
On a 12 GB card use --precision float16 --image-size 224 (anomalib's own options).

Logs to the team wandb (group "patchcore"; --entity/--project to log elsewhere, --no-wandb to skip):
scores, by_size/* against defect size, and anomaly-map grids (normal / map / defective / map).
Saves the bank to checkpoints/patchcore-c<percent>[-fp16][-s<size>][-n<k>][-<tag>]/bank.pth.

uv run scripts/patchcore.py [--coreset 0.1] [--num-neighbors 9] [--precision float32] [--image-size 256]
uv run scripts/patchcore.py --precision float16 --image-size 224      # fits a 12 GB GPU
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from anomalib.models.image.patchcore.lightning_model import Patchcore
from torch.utils.data import DataLoader

from common import ROOT
from eval_vitmae import SIZES, Frozen, SizedDefective, grid_balls, to_image
from evaluate import auroc, get_device
from golf_dataset import golf_balls
from sweep import ENTITY, PROJECT

NAMES = ("patchcore", "patchcore map mean")


class PatchCoreBalls:
    """anomalib's Patchcore driven on golf-ball crops: fit() on normal balls, then predict()."""

    def __init__(self, dev, coreset=0.1, num_neighbors=9, precision="float32", image_size=256):
        self.pc = Patchcore(coreset_sampling_ratio=coreset, num_neighbors=num_neighbors, precision=precision,
                            pre_processor=Patchcore.configure_pre_processor(image_size=(image_size, image_size)),
                            post_processor=False, evaluator=False, visualizer=False)  # we evaluate ourselves
        self.model = self.pc.model.to(dev)
        self.transform = self.pc.pre_processor.transform

    def image(self, x):
        """[N,1,128,128] grey crops in [0,1] -> the pre-processed 3-channel batch anomalib's model takes."""
        return self.transform(x.expand(-1, 3, -1, -1))

    @torch.no_grad()
    def fit(self, ds, dev, batch=32):
        self.model.train()
        for x, _ in DataLoader(ds, batch):  # training_step
            self.model(self.image(x.to(dev)))
        n = sum(len(e) for e in self.model.embedding_store)
        print(f"stored {n:,} patch embeddings, selecting the coreset", flush=True)
        self.pc.fit()  # model.subsample_embedding(coreset_sampling_ratio)
        self.model.eval()

    @torch.no_grad()
    def predict(self, x, m):
        """Ball scores [N] and anomaly maps resized to the crop and masked to the ball [N,1,128,128]."""
        out = self.model(self.image(x))  # validation_step
        a = F.interpolate(out.anomaly_map.float(), x.shape[-2:], mode="bilinear", antialias=True)
        return out.pred_score.float(), a * m


@torch.no_grad()
def scores(pc, ds, dev):
    """Per-ball scores, in NAMES order."""
    out = [[], []]
    for x, m in DataLoader(ds, 32):
        x, m = x.to(dev), m.to(dev)
        s, a = pc.predict(x, m)
        out[0].append(s.cpu())
        out[1].append((a.sum((1, 2, 3)) / m.sum((1, 2, 3))).cpu())
    return [torch.cat(o) for o in out]


def results(sv, s0, s1):
    """auroc / threshold / caught / flagged for each score, plus the averages."""
    out = {}
    for i, name in enumerate(NAMES):
        thr = sv[i].quantile(0.95).item()
        out.update({f"{name}/auroc": auroc(s0[i], s1[i]), f"{name}/threshold": thr,
                    f"{name}/caught": (s1[i] > thr).float().mean().item(),
                    f"{name}/flagged": (s0[i] > thr).float().mean().item(),
                    f"{name}/defect_score": s1[i].mean().item(), f"{name}/normal_score": s0[i].mean().item()})
    return out


@torch.no_grad()
def make_grid(pc, dev, scale, size=None, n=8):
    """Rows: normal / anomaly map / defective / anomaly map (white = `scale` or more)."""
    test = golf_balls("test")
    rows = []
    for ds in (test, SizedDefective(test, size) if size else Frozen(test)):
        x, m = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in grid_balls(n, test))))
        a = (pc.predict(x, m)[1] / scale).clamp(0, 1)
        rows += [torch.cat(list(t[:, 0]), 1) for t in (x, a)]
    return to_image(torch.cat(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coreset", type=float, default=0.1, help="share of patches kept (anomalib: 0.1)")
    p.add_argument("--num-neighbors", type=int, default=9,
                   help="bank neighbours for reweighting the ball score; 1 = plain max (anomalib: 9)")
    p.add_argument("--precision", choices=["float32", "float16"], default="float32", help="anomalib: float32")
    p.add_argument("--image-size", type=int, default=256, help="pre-processor resize (anomalib: 256)")
    p.add_argument("--out", help="folder under checkpoints/ "
                                 "(default patchcore-c<percent>[-fp16][-s<size>][-n<k>][-<tag>])")
    p.add_argument("--run-name", help="wandb run name (default: the output folder's name)")
    p.add_argument("--tag")
    p.add_argument("--entity", default=ENTITY, help="wandb account or team (default: the team's)")
    p.add_argument("--project", default=PROJECT, help="wandb project (default: the team's)")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if not a.out:
        a.out = (f"patchcore-c{a.coreset * 100:g}" + ("-fp16" if a.precision == "float16" else "")
                 + (f"-s{a.image_size}" if a.image_size != 256 else "")
                 + (f"-n{a.num_neighbors}" if a.num_neighbors != 9 else "") + (f"-{a.tag}" if a.tag else ""))
    run = wandb.init(entity=a.entity, project=a.project, group="patchcore", name=a.run_name or a.out,
                     job_type="fit", config=vars(a), tags=[a.tag] if a.tag else None,
                     mode="disabled" if a.no_wandb else None)

    torch.manual_seed(0)
    np.random.seed(0)  # anomalib's coreset projection also draws from numpy
    dev = get_device()
    out = ROOT / "checkpoints" / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"device {dev}", flush=True)

    t0 = time.time()
    pc = PatchCoreBalls(dev, a.coreset, a.num_neighbors, a.precision, a.image_size)
    pc.fit(golf_balls("train"), dev)
    bank = pc.model.memory_bank
    torch.save({"bank": bank.half().cpu(), "args": vars(a)}, out / "bank.pth")
    fit_s = time.time() - t0
    print(f"bank {tuple(bank.shape)} built in {fit_s:.0f}s, saved {(out / 'bank.pth').relative_to(ROOT)}", flush=True)
    run.summary.update({"bank_size": len(bank), "fit_s": fit_s, "device": dev})

    val, test = golf_balls("val"), golf_balls("test")
    sv, s0 = scores(pc, val, dev), scores(pc, test, dev)
    heavy = results(sv, s0, scores(pc, Frozen(test), dev))
    for name in NAMES:
        print(f"{name:18s}: test AUROC {heavy[f'{name}/auroc']:.3f}  |  threshold {heavy[f'{name}/threshold']:.4f}: "
              f"defects caught {heavy[f'{name}/caught']:.2f}, normals flagged {heavy[f'{name}/flagged']:.2f}")
    scale = 2 * heavy["patchcore/threshold"]  # white = twice the ball-score threshold
    images = {"anomaly_maps": make_grid(pc, dev, scale)}
    images.update({f"anomaly_maps_size_{s}": make_grid(pc, dev, scale, s) for s in SIZES})
    for k, im in images.items():
        im.save(out / f"{k}.png")
    run.log({**heavy, **{k: wandb.Image(im, caption="normal / anomaly map / defective / anomaly map")
                         for k, im in images.items()}})

    run.define_metric("defect_size")
    run.define_metric("by_size/*", step_metric="defect_size")
    for size in SIZES:
        r = results(sv, s0, scores(pc, SizedDefective(test, size), dev))
        print(f"size {size}: " + "  |  ".join(
            f"{n} AUROC {r[f'{n}/auroc']:.3f} caught {r[f'{n}/caught']:.2f}" for n in NAMES), flush=True)
        run.log({"defect_size": size, **{f"by_size/{k}": v for k, v in r.items()
                                          if "threshold" not in k and "flagged" not in k}})
    run.finish()


if __name__ == "__main__":
    main()
