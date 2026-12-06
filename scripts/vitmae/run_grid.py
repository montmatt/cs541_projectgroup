"""Run the whole ViTMAE decoder experiment grid, one train_mae.py subprocess per row.

Each run logs to the team wandb (group "vitmae-grid", run name "<row>-<desc>"). A subprocess per
row frees GPU memory between runs, and a crash in one row doesn't stop the others. Finished rows
are appended to checkpoints/grid_done.txt and skipped on rerun, so after a Colab disconnect just run
it again (keep checkpoints/ on Google Drive; see docs/COLAB.md).

uv run scripts/vitmae/run_grid.py               # every row not done yet
uv run scripts/vitmae/run_grid.py --dry-run     # print the commands only
uv run scripts/vitmae/run_grid.py --only 1 4 6  # a subset (row ids below)
uv run scripts/vitmae/run_grid.py --force       # rerun rows already done
Extra args after -- go to every run, e.g. `-- --epochs 1 --no-wandb` for a quick smoke test.

--tag reruns rows with other settings without touching the first grid: checkpoints get a _<tag>
suffix, run names a -<tag> suffix (plus a wandb tag), and resume uses checkpoints/grid_done_<tag>.txt.
Tagged runs count as done even with extra args; untagged runs with extra args are smoke tests
(tag "smoke": own checkpoints, never counted as done):
uv run scripts/vitmae/run_grid.py --tag ep100 --only 2 5 6 3a -- --epochs 100 --patience 10
"""
import argparse
import os
import subprocess
import sys
import time

from golf.common import ROOT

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


def main():
    p = argparse.ArgumentParser(epilog="rows: " + ", ".join(f"{r} ({d})" for r, d, _ in GRID))
    p.add_argument("--only", nargs="+", metavar="ROW", help="run only these rows")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun rows listed in the grid_done file")
    p.add_argument("--tag", help="label for a rerun with other settings (separate checkpoints, run names, resume file)")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra train_mae.py args for every run")
    a = p.parse_args()
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    if a.only and (bad := set(a.only) - {r for r, _, _ in GRID}):
        p.error(f"unknown rows: {sorted(bad)}")
    # untagged runs with extra args (smoke tests) get their own checkpoints so they never overwrite the grid's
    tag = a.tag or ("smoke" if extra else None)
    tag_args, suffix = (["--tag", tag], f"-{tag}") if tag else ([], "")
    done_file = ROOT / "checkpoints" / (f"grid_done_{tag}.txt" if tag else "grid_done.txt")

    done = set(done_file.read_text().split()) if done_file.exists() else set()
    rows = [g for g in GRID if not a.only or g[0] in a.only]
    results = []
    for row, desc, args in rows:
        if row in done and not a.force:
            print(f"[{row}] {desc}: already done, skipping (--force to rerun)")
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "vitmae" / "train_mae.py"), *args.split(),
               "--run-name", f"{row}-{desc}{suffix}", *tag_args, *extra]
        print(f"\n[{row}] {desc}: {' '.join(cmd[1:])}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        # PYTHONUNBUFFERED: show progress live (Colab pipes output, which would otherwise buffer)
        code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
        mins = (time.time() - t0) / 60
        results.append((row, desc, "ok" if code == 0 else f"FAILED ({code})", mins))
        if code == 0 and (a.tag or not extra):  # untagged smoke runs with extra args don't count as done
            done_file.parent.mkdir(exist_ok=True)
            with done_file.open("a") as f:
                f.write(row + "\n")

    if results:
        print(f"\n{'row':4s} {'run':31s} {'status':11s} minutes")
        for row, desc, status, mins in results:
            print(f"{row:4s} {desc + suffix:31s} {status:11s} {mins:6.1f}")
        print("metrics: wandb project, group vitmae-grid")
    if any(s != "ok" for _, _, s, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
