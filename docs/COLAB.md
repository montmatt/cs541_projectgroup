# Running the ViTMAE experiment grid on Google Colab

This guide runs `scripts/vitmae/run_grid.py` (10 runs: zero-shot and finetuned decoders on a frozen,
pretrained ViT-L MAE encoder) on a Colab GPU. Every run logs to the **team** wandb entity
`neelawsare-worcester-polytechnic-institute`, project `golf-ball-defect-detection`, group `vitmae-grid`.

Each block below is one notebook cell. Run them in order in a new notebook.

## 1. Pick a GPU runtime

*Runtime → Change runtime type → GPU.* On Colab Pro, pick an A100 or L4; a T4 also works, just slower.
Then check that the GPU is attached:

```python
!nvidia-smi
```

## 2. Mount Google Drive for checkpoints

Colab's disk is wiped when the session ends, so `checkpoints/` lives on Drive. That keeps three
things across sessions: the 1.3 GB pretrained MAE weights (downloaded once), every trained decoder,
and `grid_done.txt`, the list of finished rows that makes the grid resumable.

```python
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/cs541/checkpoints
```

## 3. Get the code (and data)

The repo is public, so no token is needed. The cleaned dataset (`data/cleaned_final/`, 22 MB) is
checked into git, so cloning also brings the data. Rerunning this cell on a later session pulls the
latest commits instead of cloning again.

```python
BRANCH = "dan-vitmae-decoders"  # use "dan-vitmae-decoders-impl" until the PR into it is merged
%cd /content
![ -d cs541_projectgroup ] || git clone -b {BRANCH} https://github.com/montmatt/cs541_projectgroup.git
%cd /content/cs541_projectgroup
!git checkout -q {BRANCH} && git pull -q
!ln -sfn /content/drive/MyDrive/cs541/checkpoints checkpoints
!ls -l checkpoints
```

`checkpoints` should show as a link (`->`) pointing at the Drive folder.

## 4. Install dependencies

The project is managed with uv (see `pyproject.toml`). `uv sync` downloads a Python version that
matches the project (≥3.12) and installs the CUDA build of PyTorch from PyPI into `.venv`. It takes
a minute or two; Colab's own Python packages aren't used.

```python
!pip install -q uv   # only bootstraps uv itself; the project's packages go through uv
!uv sync
```

## 5. Log in to wandb (team, not personal)

1. Get your API key from https://wandb.ai/authorize.
2. In Colab, open **Secrets** (the key icon in the left sidebar), add a secret named
   `WANDB_API_KEY` with the key as its value, and turn on notebook access.

```python
import os
from google.colab import userdata
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
```

The API key only says *who* you are. *Where* runs go is set in the code: `train_mae.py` passes
`entity="neelawsare-worcester-polytechnic-institute"` to `wandb.init`, so runs land in the team even
if your personal account is your default. You must be a member of the team. Check by opening
https://wandb.ai/neelawsare-worcester-polytechnic-institute. Using Secrets keeps the key out of
the notebook, so you can share the notebook safely.

## 6. Self-check on the GPU

On the first session this downloads the pretrained weights to Drive (1.3 GB). It then checks that
the weights load and the decoders work, and prints time and memory per training batch for each
decoder type. Multiply the time by 66 (batches per epoch) for a rough epoch time.

```python
!uv run -m golf.vitmae
```

## 7. Smoke test the grid (optional, about 3 minutes)

Runs two rows end to end (one zero-shot, one trained for a single epoch) without logging to wandb.
Smoke runs (untagged, with extra args) save to `_smoke` checkpoints, so they never overwrite the grid's,
and aren't recorded as done.

```python
!uv run scripts/vitmae/run_grid.py --only 0 3a -- --epochs 1 --no-wandb
```

## 8. Run the grid

```python
!uv run scripts/vitmae/run_grid.py --dry-run   # see the 10 commands first
!uv run scripts/vitmae/run_grid.py
```

Output streams live: each run prints its epochs, then its 4 scores (MSE mean/peak, SSIM mean/peak),
and the wrapper ends with a summary table. Runs train for up to 40 epochs with early stopping
(patience 5).

**If the session disconnects**, rerun cells 2–5 and then `!uv run scripts/vitmae/run_grid.py`. Rows listed in
`checkpoints/grid_done.txt` are skipped; the row that was cut off starts over. To rerun specific
rows: `--only 1 4 --force`.

## 9. Look at the results

Open https://wandb.ai/neelawsare-worcester-polytechnic-institute/golf-ball-defect-detection and
filter or group by **Group = vitmae-grid** (the conv-AE sweep runs share this project).

- **Charts:** each score gets its own panel section (`mse mean/`, `ssim peak/`, …) with `auroc`,
  `caught`, `flagged` (detection rates at the 5% false-alarm threshold) and `threshold`. Each run logs
  these once, so switch a panel to a **bar chart** to compare runs side by side. `train_loss` /
  `val_loss` per epoch are there for the trained rows. (Runs from before this change only have the
  scores in their summary: use the Runs table columns or `grid_results.py` for those.)
- **Runs table:** add columns such as `mse mean/auroc`. Run names start with the grid row (`0-`, `0c-`, `1-`, …).
- **Media:** each run's `reconstructions` image. Rows are normal balls / reconstruction / defective
  balls / reconstruction.

**Tables for notes or the paper:** `grid_results.py` prints markdown tables from wandb: the
scores per run, and a training table showing which runs were still improving when they stopped
(those need more epochs). It runs anywhere you're logged in to wandb, including your laptop:

```python
!uv run scripts/vitmae/grid_results.py                 # AUROC; --field caught|flagged|threshold, --out results.md
```

Trained decoders are saved to Drive under `MyDrive/cs541/checkpoints/mae_*.pt`, Colab's working copy.
The grid's decoders are also published in the team's Hugging Face org
([`golf-ball-defect-detection/golf-vitmae-decoders`](https://huggingface.co/golf-ball-defect-detection/golf-vitmae-decoders)), the place to get them outside Colab;
upload new ones as described in section 11. Re-score one with
`!uv run scripts/evaluate.py checkpoints/<file>.pt --mae [--eval-mask hide]`.

Keep in mind that even an untrained model gets about 0.99 SSIM-peak AUROC on the synthetic defects
(see [`VITMAE.md`](VITMAE.md)), so treat the SSIM numbers relative to that floor. [`VITMAE_RESULTS.md`](VITMAE_RESULTS.md)
explains each metric and records the results and observations from the 40- and 100-epoch grids.

## 10. More experiments (e.g. longer training)

Rerun rows with other settings under a **tag**, so the first grid isn't overwritten:

```python
!uv run scripts/vitmae/run_grid.py --tag ep100 --only 2 5 6 3a -- --epochs 100 --patience 10
```

Everything after `--` goes to each `train_mae.py` run. The tag is added to the checkpoint names
(`mae_vit_d8_random_ep100.pt`) and run names (`2-vit-d8-random-ep100`), and set as a wandb tag.
Resume works the same way after a disconnect (rerun the same command). Finished rows are recorded in
`checkpoints/grid_done_ep100.txt`, separate from the first grid's file. Tagged runs stay in group
`vitmae-grid`, so `grid_results.py` lists them alongside the originals for comparison. Use a new tag
for each new setting.

## 11. Save checkpoints to Hugging Face (optional)

Uploading doesn't need Colab. The checkpoints are already on Drive, so the usual way is to push from
your own machine through Google Drive for desktop (see [`HF_CHECKPOINTS.md`](HF_CHECKPOINTS.md)). To push from the notebook instead, add a write token to Colab Secrets as `HF_TOKEN` (same steps
as in that file), then:

```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
!uv run scripts/vitmae/hf_checkpoints.py push --dry-run   # checkpoints/ here is the Drive folder
!uv run scripts/vitmae/hf_checkpoints.py push
```
