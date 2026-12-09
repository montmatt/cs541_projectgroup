"""Markdown comparison tables from results/web_test/*.csv (score_models.py, score_patchcore.py).

Per score: web AUROC (defective vs normal web balls) with a bootstrap CI; caught/flagged at the
threshold = 95th percentile of the normal val balls; the same with the threshold calibrated on web
normals instead (`calibrated`); the synthetic-defect AUROC for reference.
uv run scripts/web_test/tables.py [--dir results/web_test] [--out <dir>/tables.md]
uv run scripts/web_test/tables.py --examples small-ae "mse peak"   # + PNG: top-scored normals / lowest-scored defects
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from golf.common import ROOT
from golf.dataset import CLEANED
from golf.metrics import auroc

OUT = ROOT / "results" / "web_test"
ORDER = ["image-stats", "patchcore", "vitmae-zero-shot", "vitmae-causal-d8", "vitmae-vit-d8", "small-ae", "untrained-ae"]


def ci(normal, defect, n=1000):
    """95% bootstrap interval of the AUROC (resampling each class)."""
    g = torch.Generator().manual_seed(0)
    pick = lambda t: t[torch.randint(len(t), (len(t),), generator=g)]
    a = torch.tensor([auroc(pick(normal), pick(defect)) for _ in range(n)])
    return f"{a.quantile(0.025).item():.2f}–{a.quantile(0.975).item():.2f}"


def calibrated(normal, defect, n=200):
    """Caught/flagged with the threshold = 95th percentile of a random half of the web normals,
    flagged measured on the other half; averaged over n splits. Uses no defects to set it."""
    g = torch.Generator().manual_seed(0)
    caught = flagged = 0
    for _ in range(n):
        p = torch.randperm(len(normal), generator=g)
        thr = normal[p[: len(p) // 2]].quantile(0.95)
        caught += (defect > thr).float().mean().item() / n
        flagged += (normal[p[len(p) // 2:]] > thr).float().mean().item() / n
    return f"{caught:.0%}", f"{flagged:.0%}"


def load(path):
    rows = list(csv.DictReader(open(path)))
    names = [k for k in rows[0] if k not in ("split", "defect", "file")]
    col = lambda rs, n: torch.tensor([float(r[n]) for r in rs])
    by = lambda f: [r for r in rows if f(r)]
    web = by(lambda r: r["split"] == "web")
    sets = {"val": by(lambda r: r["split"] == "val"), "test": by(lambda r: r["split"] == "test"),
            "test-defective": by(lambda r: r["split"] == "test-defective"),
            "defect": [r for r in web if r["defect"] == "True"], "normal": [r for r in web if r["defect"] == "False"]}
    return names, {n: {k: col(v, n) for k, v in sets.items()} for n in names}, {k: len(v) for k, v in sets.items()}


def examples(model, score, n=10, OUT=OUT):
    """Rows: the n web normals scored highest, then the n defective balls scored lowest."""
    rows = [r for r in csv.DictReader(open(OUT / f"{model}.csv")) if r["split"] == "web"]
    rows.sort(key=lambda r: float(r[score]))
    normal, defect = [r for r in rows if r["defect"] == "False"], [r for r in rows if r["defect"] == "True"]
    strip = lambda rs: np.hstack([np.asarray(Image.open(CLEANED / r["file"]).convert("L")) for r in rs])
    out = OUT / f"{model}_{score.replace(' ', '-')}_examples.png"
    Image.fromarray(np.vstack([strip(normal[::-1][:n]), strip(defect[:n])])).save(out)
    print(f"saved {out.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=str(OUT), help="folder of <model>.csv files")
    p.add_argument("--out", help="default: <dir>/tables.md")
    p.add_argument("--examples", nargs=2, metavar=("MODEL", "SCORE"))
    a = p.parse_args()
    out = Path(a.dir)
    if a.examples:
        return examples(*a.examples, OUT=out)
    models = sorted((f.stem for f in out.glob("*.csv")), key=lambda m: ORDER.index(m) if m in ORDER else 99)
    rows, counts = [], None
    for m in models:
        names, s, counts = load(out / f"{m}.csv")
        for n in names:
            x = s[n]
            thr = x["val"].quantile(0.95).item()
            pct = lambda t: f"{(t > thr).float().mean().item():.0%}"
            rows.append([m, n, f"{auroc(x['normal'], x['defect']):.3f}", ci(x["normal"], x["defect"]), pct(x["defect"]),
                         pct(x["normal"]), *calibrated(x["normal"], x["defect"]), f"{auroc(x['test'], x['test-defective']):.3f}"])
    cols = ["Model", "Score", "Web AUROC", "95% CI", "Caught", "Flagged", "Caught (web-cal.)", "Flagged (web-cal.)", "Synthetic AUROC"]
    lines = ["| " + " | ".join(cols) + " |", "|---|---|" + "---:|" * (len(cols) - 2)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    note = (f"\nWeb test set: {counts['defect']} defective vs {counts['normal']} normal balls (caught / flagged at the "
            f"threshold = 95th percentile of the {counts['val']} normal val balls). Web-cal.: threshold = 95th percentile of a random half of the web normals, flagged measured on the other half, mean of 200 splits. Synthetic: {counts['test']} normal "
            f"test balls vs their Defective copies.\n")
    text = "\n".join(lines) + "\n" + note
    Path(a.out or out / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
