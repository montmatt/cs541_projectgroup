"""Run the whole ViTMAE decoder experiment grid, one train_mae.py subprocess per row.

Each run logs to the team wandb (group "vitmae-grid", run name "<row>-<desc>"). A subprocess per
row frees GPU memory between runs, and a crash in one row doesn't stop the others. Finished rows
are appended to checkpoints/grid_done.txt and skipped on rerun, so after a Colab disconnect just run
it again (keep checkpoints/ on Google Drive; see docs/COLAB.md).

uv run scripts/run_grid.py               # every row not done yet
uv run scripts/run_grid.py --dry-run     # print the commands only
uv run scripts/run_grid.py --only 1 4 6  # a subset (row ids below)
uv run scripts/run_grid.py --force       # rerun rows already done
Extra args after -- go to every run, e.g. `-- --epochs 1 --no-wandb` for a quick smoke test.
"""
import argparse
import os
import subprocess
import sys
import time

from common import ROOT

# Encoder: pretrained ViT-L, frozen, in every row. "init" is the decoder's starting weights.
GRID = [
    ("0", "vit-zeroshot", "--decoder vit --zero-shot"),
    ("0c", "causal-zeroshot", "--decoder causal --zero-shot"),
    ("1", "vit-d8-pretrained", "--decoder vit --init pretrained"),
    ("2", "vit-d8-random", "--decoder vit --init random"),
    ("3a", "vit-d1-pretrained", "--decoder vit --init pretrained --depth 1"),
    ("3b", "vit-d2-pretrained", "--decoder vit --init pretrained --depth 2"),
    ("3c", "vit-d4-pretrained", "--decoder vit --init pretrained --depth 4"),
    ("4", "causal-d8-pretrained", "--decoder causal --init pretrained"),
    ("5", "causal-d8-random", "--decoder causal --init random"),
    ("6", "upconv", "--decoder upconv"),
]
DONE = ROOT / "checkpoints" / "grid_done.txt"


def main():
    p = argparse.ArgumentParser(epilog="rows: " + ", ".join(f"{r} ({d})" for r, d, _ in GRID))
    p.add_argument("--only", nargs="+", metavar="ROW", help="run only these rows")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun rows listed in grid_done.txt")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra train_mae.py args for every run")
    a = p.parse_args()
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    if a.only and (bad := set(a.only) - {r for r, _, _ in GRID}):
        p.error(f"unknown rows: {sorted(bad)}")

    done = set(DONE.read_text().split()) if DONE.exists() else set()
    rows = [g for g in GRID if not a.only or g[0] in a.only]
    results = []
    for row, desc, args in rows:
        if row in done and not a.force:
            print(f"[{row}] {desc}: already done, skipping (--force to rerun)")
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "train_mae.py"), *args.split(),
               "--run-name", f"{row}-{desc}", *extra]
        print(f"\n[{row}] {desc}: {' '.join(cmd[1:])}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        # PYTHONUNBUFFERED: show progress live (Colab pipes output, which would otherwise buffer)
        code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
        mins = (time.time() - t0) / 60
        results.append((row, desc, "ok" if code == 0 else f"FAILED ({code})", mins))
        if code == 0 and not extra:  # smoke runs with extra args don't count as done
            DONE.parent.mkdir(exist_ok=True)
            with DONE.open("a") as f:
                f.write(row + "\n")

    if results:
        print("\nrow  run                     status      minutes")
        for row, desc, status, mins in results:
            print(f"{row:4s} {desc:23s} {status:11s} {mins:6.1f}")
        print("metrics: wandb project, group vitmae-grid")
    if any(s != "ok" for _, _, s, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
