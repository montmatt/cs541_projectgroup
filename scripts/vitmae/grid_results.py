"""Print the ViTMAE grid results from the team wandb as markdown tables (read-only).

Table 1: one score field (default AUROC) for MSE/SSIM mean/peak, per run.
Table 2 (trained runs): where training stopped, the best val epoch, and whether val loss was still
falling, which tells you if a row needs more epochs.

uv run scripts/vitmae/grid_results.py                    # AUROC
uv run scripts/vitmae/grid_results.py --field caught     # or flagged / threshold
uv run scripts/vitmae/grid_results.py --out results.md   # also save to a file
Needs `wandb login` (one-time per machine).
"""
import argparse

import wandb

from golf.common import ENTITY, PROJECT
from golf.metrics import NAMES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="vitmae-grid")
    p.add_argument("--field", default="auroc", choices=["auroc", "caught", "flagged", "threshold"])
    p.add_argument("--out", help="also write the tables to this markdown file")
    a = p.parse_args()

    runs = wandb.Api(timeout=60).runs(f"{ENTITY}/{PROJECT}", filters={"group": a.group, "state": "finished"})
    runs = sorted(runs, key=lambda r: r.created_at)
    fmt = "{:.4f}" if a.field == "threshold" else "{:.3f}"

    lines = [f"### Test {a.field}", "", "| run | " + " | ".join(NAMES) + " |", "|---" * (len(NAMES) + 1) + "|"]
    for r in runs:
        cells = [fmt.format(r.summary[f"{n}/{a.field}"]) if f"{n}/{a.field}" in r.summary else "—" for n in NAMES]
        lines.append(f"| {r.name} | " + " | ".join(cells) + " |")

    lines += ["", "### Training", "", "| run | stopped at | best epoch | best val | improved in last 5 epochs |",
              "|---|---|---|---|---|"]
    for r in runs:
        if r.job_type != "train":
            continue
        h = [x for x in r.scan_history(keys=["epoch", "val_loss"]) if x.get("val_loss") is not None]
        if not h:  # no per-epoch history (older or partial run)
            continue
        best = min(h, key=lambda x: x["val_loss"])
        improving = "yes" if best["epoch"] > h[-1]["epoch"] - 5 else "no"
        lines.append(f"| {r.name} | {h[-1]['epoch']} | {best['epoch']} | {best['val_loss']:.4f} | {improving} |")
    lines += ["", "\"yes\" with a run that hit the epoch cap means it was still learning: give it more epochs."]

    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
