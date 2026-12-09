"""Paper figures -> report/figures/ (examples.pdf, recon.pdf, auroc_scatter.pdf), in Times New Roman to match the paper.

examples: rows = normal test balls, their synthetic Defective copies, real damaged web balls, normal web balls.
recon: trained ViTMAE (prefix-causal, 8 blocks, 100 epochs) on hand-picked, well-framed web balls;
       rows = input, reconstruction, squared error (one shared scale, square-rooted for visibility).
losses: training curves from wandb (needs `wandb login`).
auroc_scatter: synthetic vs web AUROC of every model/score in results/web_test/*.csv.

uv run --with matplotlib scripts/web_test/figures.py   # matplotlib is not a project dependency
"""
import importlib.util

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from golf.common import ROOT  # noqa: E402
from golf.dataset import Defective, golf_balls, web_test  # noqa: E402
from golf.metrics import auroc, get_device  # noqa: E402

OUT = ROOT / "report" / "figures"
WEB = ROOT / "results" / "web_test"
CK = ROOT / "checkpoints"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8})
# Ball fills its crop (box ~ whole crop) and the photo is framed on the ball, checked by eye.
# ponytail: hand-picked; pick again if the web set changes.
RECON = [("e7a602de75fe_0", "gouge"), ("e098278cf03d_0", "cracks"), ("ed5124a73815_0", "dirt"),
         ("776b6381577a_0", "crack"), ("a1eae8a73dc6_0", "normal"), ("3ae2ceb3deb6_0", "brand text")]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "web_test" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def spread(n_total, n=8):
    return np.linspace(0, n_total - 1, n).astype(int).tolist()


def grid(rows, labels, name, cols=None, width=3.3):
    """rows: list of [N,128,128] tensors in [0,1]; one label per row, optional one title per column."""
    n = len(rows[0])
    fig, axes = plt.subplots(len(rows), n, figsize=(width, width * 0.8 * len(rows) / n + (0.2 if cols else 0)),
                             squeeze=False)
    for r, (imgs, lab) in enumerate(zip(rows, labels)):
        for c in range(n):
            ax = axes[r, c]
            ax.imshow(imgs[c].numpy(), cmap="gray", vmin=0, vmax=1, interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if c == 0:
                ax.set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=3)
            if r == 0 and cols:
                ax.set_title(cols[c], fontsize=7, pad=2)
    fig.subplots_adjust(left=0.2, right=1, top=0.9 if cols else 1, bottom=0, wspace=0.03, hspace=0.03)
    fig.savefig(OUT / name, dpi=300)
    print(f"saved {(OUT / name).relative_to(ROOT)}")


def examples():
    test, web = golf_balls("test"), web_test()
    bad = torch.nonzero(web.defect).flatten().tolist()
    good = torch.nonzero(~web.defect).flatten().tolist()
    pick = lambda ds, idx: torch.stack([ds[i][0][0] for i in idx])
    idx = spread(len(test))
    rows = [pick(test, idx), pick(Defective(test), idx),
            pick(web, [bad[i] for i in spread(len(bad))]), pick(web, [good[i] for i in spread(len(good))])]
    grid(rows, ["Normal\n(test split)", "Synthetic\ndamage", "Real damage\n(web)", "Normal\n(web)"], "examples.pdf")


@torch.no_grad()
def recon():
    from golf.vitmae import load_trained
    dev = get_device()
    model = load_trained(CK / "mae_causal_d8_pretrained_ep100.pt").to(dev).eval()
    web = web_test()
    where = {f.split("/")[-1].removesuffix(".jpg"): i for i, f in enumerate(web.files)}
    x, m = (torch.stack(t) for t in zip(*(web[where[f]] for f, _ in RECON)))
    y = model(x.to(dev)).cpu() * m
    err = (x - y) ** 2 * m
    err = (err / err.amax()).sqrt()
    grid([x[:, 0], y[:, 0], err[:, 0]], ["Input", "Output", "Squared\nerror"], "recon.pdf",
         cols=[c for _, c in RECON])


def scatter():
    t = _module("tables")
    label = {"patchcore": "PatchCore", "vitmae-zero-shot": "ViTMAE zero-shot", "vitmae-causal-d8": "ViTMAE trained",
             "vitmae-vit-d8": None, "small-ae": "Small AE", "untrained-ae": "Untrained AE", "image-stats": "Image statistics"}
    marker = lambda s: "o" if "mean" in s else "^" if "peak" in s or s == "patchcore" else "D"  # patchcore = max-patch score
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    for i, (model, name) in enumerate((m, n) for m, n in label.items() if n):  # vit-d8 skipped: same as the causal one
        names, s, _ = t.load(WEB / f"{model}.csv")
        for n in names:
            x, y = auroc(s[n]["test"], s[n]["test-defective"]), auroc(s[n]["normal"], s[n]["defect"])
            ax.scatter(x, y, s=18, marker=marker(n), color=plt.cm.tab10(i))
        ax.scatter([], [], s=18, marker="s", color=plt.cm.tab10(i), label=name)
    for mk, txt in (("o", "mean score"), ("^", "peak score"), ("D", "image statistic")):
        ax.scatter([], [], marker=mk, color="gray", s=18, label=txt)
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.7)
    ax.set_xlabel("Synthetic-damage AUROC")
    ax.set_ylabel("Real-damage (web) AUROC")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.25, 1.0)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "auroc_scatter.pdf")
    print(f"saved {(OUT / 'auroc_scatter.pdf').relative_to(ROOT)}")


def losses():
    """Left: small AE (sweep best, wandb run 0rfyew3h) train / val masked MSE. Right: val loss of the trained
    ViTMAE decoders over the 100-epoch budget (wandb group vitmae-grid; ImageNet-normalized units)."""
    import wandb
    from golf.common import ENTITY, PROJECT
    api = wandb.Api()
    hist = lambda run_id: [r for r in api.run(f"{ENTITY}/{PROJECT}/{run_id}").history(samples=1000, pandas=False)
                           if r.get("val_loss") is not None]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.3, 1.6))
    h = hist("0rfyew3h")
    a.plot([r["epoch"] + 1 for r in h], [r["train_loss"] for r in h], label="train")
    a.plot([r["epoch"] + 1 for r in h], [r["val_loss"] for r in h], label="val")
    a.set_title("Small AE", fontsize=8, pad=2)
    a.legend(fontsize=6, frameon=False)
    for run_id, name in (("jir0g1o9", "bidir. 8"), ("0amyzgcg", "causal 8"), ("95sh3o7p", "bidir. 1"),
                         ("1s5wplt4", "bidir. 8 rand."), ("6e005147", "upconv")):
        h = hist(run_id)
        b.plot([r["epoch"] + 1 for r in h], [r["val_loss"] for r in h], label=name, lw=1)
    b.set_title("ViTMAE decoders (val)", fontsize=8, pad=2)
    b.legend(fontsize=5.5, frameon=False)
    for ax in (a, b):
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        ax.tick_params(labelsize=6)
    a.set_ylabel("Masked MSE")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(OUT / "losses.pdf")
    print(f"saved {(OUT / 'losses.pdf').relative_to(ROOT)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    examples()
    recon()
    scatter()
    losses()  # needs wandb login
