# Golf Ball Defect Detection (CS541 Final Project)

Unsupervised defect detection for golf balls: an autoencoder is trained on normal balls only, and a high reconstruction error flags a damaged ball. We compare a tuned conv autoencoder, a frozen pretrained ViTMAE with newly trained decoders, and PatchCore, on synthetic defects and on a hand-verified set of real damaged balls from the web.

**Team:** Neel Awsare, Daniel Gwon, Matthew Montero, Onkar Dhillon

**Final Paper**: [`report/paper.pdf`](report/paper.pdf)

## Results

AUROC, normal vs. damaged balls. Synthetic = 241 normal test balls vs. the same balls with generated damage (heavy scratches, cracks, chunks). Web = 275 real crops (104 defective, 171 normal).

| Model | Synthetic AUROC | Web AUROC |
|---|---:|---:|
| Conv autoencoder (sweep best) | 0.983 | 0.820 |
| ViTMAE-L, frozen encoder + trained decoder | 0.983–0.989 | 0.74–0.87 |
| PatchCore (anomaly-map mean) | 0.967 | **0.923** (69% of defects caught at 6% false alarms) |

Synthetic damage is much easier than real damage: models at 0.95–0.99 synthetic drop to 0.74–0.87 on real balls, and only PatchCore holds up. Details: [`docs/VITMAE_RESULTS.md`](docs/VITMAE_RESULTS.md), [`docs/WEB_TEST_RESULTS.md`](docs/WEB_TEST_RESULTS.md).

`wandb login` is needed for sweeps and grid runs; `uv run hf auth login` (or `HF_TOKEN`) for pushing checkpoints.

## Repository layout

| Path | Contents |
|---|---|
| [`golf/`](golf) | shared library: data loader, models, metrics, ViTMAE port (`uv run -m golf.<module>` runs a self-check) |
| [`scripts/`](scripts) | command-line tools: `data/`, `cleaning/`, `autoencoder/`, `vitmae/`, `patchcore/`, `web_test/`, and `evaluate.py` |
| [`data/`](data) | datasets: raw sources, 128×128 crops, cleaned data the loader reads, cleaning reports |
| [`docs/`](docs) | write-ups and guides (below) |
| [`results/web_test/`](results/web_test) | per-ball scores, tables and example grids for the web test set |
| [`report/`](report) | the LaTeX paper (git subtree of the Overleaf project) |

Gitignored: `checkpoints/`, `wandb/`, `data/work/`.

## Data

All three training sets contain only normal balls; real damaged balls exist only in the web test set. **Never delete `data/raw/*-original/`**: the NDJSON files point into them.

| Dataset | Images | Source |
|---|---:|---|
| `golf-ball-roboflow` | 2188 | [Roboflow Universe](https://universe.roboflow.com/young-jin-park-6vhep/golf-ball-5sqna) |
| `golf-ball-detection` | 989 | [Ultralytics](https://platform.ultralytics.com/xu-wen/datasets/golf-ball-detection) |
| `golf-ball` | 60 | [Ultralytics](https://platform.ultralytics.com/shark-heron/datasets/golf-ball) |
| `web-test-set` | 413 (275 cleaned crops) | Google Images; manually verified, defect label per ball |

The three training sets are cropped to 128×128 circular-masked grayscale and cleaned (SHA-256, pHash, blur) to 2,731 crops. Everything about the data: [`data/README.md`](data/README.md), [`data/DATA_CLEANING.md`](data/DATA_CLEANING.md).

## Documentation

| File | What's in it |
|---|---|
| [`data/README.md`](data/README.md) | datasets, sources, NDJSON format, cropping rules, web test set tooling |
| [`data/DATA_CLEANING.md`](data/DATA_CLEANING.md) | cleaning pipeline: thresholds, results, limitations |
| [`docs/AUTOENCODER.md`](docs/AUTOENCODER.md) | conv autoencoder, evaluation protocol, wandb sweep, best config |
| [`docs/VITMAE.md`](docs/VITMAE.md) | pretrained ViTMAE decoders (`vit`, `causal`, `upconv`), commands, summary |
| [`docs/VITMAE_RESULTS.md`](docs/VITMAE_RESULTS.md) | metric definitions, full 40/100-epoch grid results, observations |
| [`docs/PREFIX_CAUSAL.md`](docs/PREFIX_CAUSAL.md), [`docs/UPCONV_DECODER.md`](docs/UPCONV_DECODER.md) | how the `causal` and `upconv` decoders work |
| [`docs/WEB_TEST_RESULTS.md`](docs/WEB_TEST_RESULTS.md) | all models on real defects, thresholds, failure examples |
| [`docs/COLAB.md`](docs/COLAB.md) | running the ViTMAE grid on Google Colab |
| [`docs/HF_CHECKPOINTS.md`](docs/HF_CHECKPOINTS.md) | pushing/pulling checkpoints on Hugging Face |
| [`docs/OVERLEAF.md`](docs/OVERLEAF.md) | syncing and editing the paper |
| [`docs/final_project_assignment.pdf`](docs/final_project_assignment.pdf) | assignment and grading rubric |
