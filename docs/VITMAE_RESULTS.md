# ViTMAE decoder study: metrics and results

A frozen, pretrained ViTMAE-Large encoder with a range of finetuned decoders, scored as golf ball anomaly
detectors. This page explains how runs are evaluated, collects the results of the experiment grid at
two training budgets (40 and 100 epochs), and records what we learned. For the code, the
commands and the model description, see [`VITMAE.md`](VITMAE.md).
[`COLAB.md`](COLAB.md) covers running the grid.

## Setup

**Model.** The encoder is Meta's MAE ViT-L/16 (`mae_visualize_vit_large.pth`), frozen in every run.
MAE is from He, Chen, Xie, Li, Dollár and Girshick, *Masked Autoencoders Are Scalable Vision Learners*,
CVPR 2022 ([arXiv:2111.06377](https://arxiv.org/abs/2111.06377)).
Only the decoder trains. Images (128×128 grayscale crops) are upsampled to 224×224, repeated to 3
channels and ImageNet-normalized. The model sees 25% of the patches and predicts the other 75%.

| row | decoder | depth | decoder init | trainable params |
|---|---|---|---|---|
| 0 | vit (bidirectional) | 8 | pretrained, **not trained** (zero-shot) | 26.1M |
| 0c | causal (prefix-causal) | 8 | pretrained bidirectional weights, **not trained** | 26.1M |
| 1 | vit | 8 | pretrained | 26.1M |
| 2 | vit | 8 | random | 26.1M |
| 3a / 3b / 3c | vit | 1 / 2 / 4 | pretrained (first *d* blocks) | 4.1M / 7.2M / 13.5M |
| 4 | causal | 8 | pretrained | 26.1M |
| 5 | causal | 8 | random | 26.1M |
| 6 | upconv | – | random | 12.8M |

**Training.** The loss is MSE on the masked patches, ball pixels only, in ImageNet-normalized units.
AdamW, lr 1.5e-4, batch 32, one seed (0). Early stopping is on the same loss over val, using fixed
masks. Two budgets:
- **40 epochs, patience 5** (the first grid).
- **100 epochs, patience 10** (`--tag ep100`): the same rows retrained from scratch.

**Evaluation data.** No real damaged balls exist yet. Each split feeds a different part of the
evaluation:

| split | used for |
|---|---|
| train (2,088 normal balls) | training the decoder |
| val (402 normal balls) | early stopping (val loss) and the detection **threshold** |
| test (241 normal balls) | `auroc` and `flagged` |
| `Defective(test)` | `auroc` and `caught`: the same 241 test balls with heavy synthetic damage painted on (scratches, cracks, gouges, scuff patches, broken-off chunks) |

For scoring, each test image is reconstructed with 4 fixed complementary masks (each pass keeps one
quarter visible, as in training), so every patch is predicted from context and the full image is
covered.

## Metrics

### The 4 anomaly scores

Each score is one number per ball: how far the reconstruction is from the real image, inside the
ball only. A damaged ball should reconstruct badly, because the decoder only learned normal balls.

| | **mean**: average over the ball | **peak**: worst 9×9 neighborhood |
|---|---|---|
| **MSE**: squared brightness error | `mse mean` | `mse peak` |
| **1 − SSIM**: structural difference | `ssim mean` | `ssim peak` |

- **MSE** compares pixel brightness (pixels are 0–1). An `mse mean` of 0.014 is a typical error
  of about 0.12 brightness.
- **1 − SSIM** compares local brightness, contrast and texture in 11×11 Gaussian windows. It measures
  whether patterns match, not exact values. It runs from 0 (identical) to 2 (inverted structure).
- **mean** averages the error map over the ball, so a small scratch is diluted by the rest of the ball.
- **peak** blurs the error map with a 9×9 box and takes the maximum, so one bad spot sets the score.
  It's built for small, localized damage.

### The 4 numbers per score

| metric | question it answers | computed on |
|---|---|---|
| `auroc` | Can this score separate the two groups at all? Probability that a random defective ball scores higher than a random normal one; 0.5 = chance, 1.0 = perfect. No threshold involved. | test normals vs `Defective(test)` |
| `threshold` | Where would a deployed system draw the line? The 95th percentile of normal val scores, aiming for 5% false alarms. | val normals |
| `caught` | What share of damaged balls get flagged at that threshold? (recall) | `Defective(test)` |
| `flagged` | What share of normal balls get flagged at that threshold? (false-alarm rate; target 5%) | test normals |

AUROC is the metric for comparing models. Caught and flagged show how a model does at one cutoff
chosen without seeing test data, which is closer to deployment. The two can disagree (observation 2).

### Training metrics

`train_loss` and `val_loss` are the masked-patch reconstruction loss in ImageNet-normalized units,
so they aren't on the same scale as the test scores. Lower val loss means better reconstruction,
not better detection. Rows 1 and 3a differ by 0.035 in val loss but by 0.001–0.002 in MSE-mean AUROC.

## Results

Each table shows the 40-epoch run next to the ep100 run for every row. The zero-shot rows don't
train, so their two columns are identical by construction.

### Test AUROC

| run | mse mean (40) | mse mean (100) | mse peak (40) | mse peak (100) | ssim mean (40) | ssim mean (100) | ssim peak (40) | ssim peak (100) |
|---|---|---|---|---|---|---|---|---|
| 0 vit zero-shot | 0.979 | 0.979 | 0.951 | 0.951 | 0.925 | 0.925 | 0.953 | 0.953 |
| 0c causal zero-shot | 0.944 | 0.944 | 0.886 | 0.886 | 0.952 | 0.952 | 0.895 | 0.895 |
| 1 vit d8 pretrained | 0.988 | 0.989 | 0.974 | 0.978 | 0.952 | 0.952 | 0.969 | 0.967 |
| 2 vit d8 random | 0.983 | 0.989 | 0.963 | 0.974 | 0.917 | 0.930 | 0.840 | 0.935 |
| 3a vit d1 pretrained | 0.987 | 0.987 | 0.962 | 0.968 | 0.942 | 0.943 | 0.955 | 0.966 |
| 3b vit d2 pretrained | 0.987 | 0.988 | 0.966 | 0.969 | 0.941 | 0.944 | 0.963 | 0.975 |
| 3c vit d4 pretrained | 0.987 | 0.989 | 0.970 | 0.976 | 0.943 | 0.946 | 0.969 | 0.963 |
| 4 causal d8 pretrained | 0.987 | 0.989 | 0.969 | 0.978 | 0.947 | 0.953 | 0.973 | 0.978 |
| 5 causal d8 random | 0.984 | 0.987 | 0.964 | 0.969 | 0.918 | 0.927 | 0.835 | 0.940 |
| 6 upconv | 0.986 | 0.987 | 0.966 | 0.969 | 0.930 | 0.933 | 0.942 | 0.947 |

### Defects caught (at the val threshold)

| run | mse mean (40) | mse mean (100) | mse peak (40) | mse peak (100) | ssim mean (40) | ssim mean (100) | ssim peak (40) | ssim peak (100) |
|---|---|---|---|---|---|---|---|---|
| 0 vit zero-shot | 72% | 72% | 64% | 64% | 10% | 10% | 83% | 83% |
| 0c causal zero-shot | 71% | 71% | 42% | 42% | 31% | 31% | 9% | 9% |
| 1 vit d8 pretrained | 83% | 84% | 79% | 79% | 29% | 27% | 89% | 90% |
| 2 vit d8 random | 83% | 90% | 81% | 79% | 24% | 27% | 7% | 17% |
| 3a vit d1 pretrained | 87% | 86% | 76% | 79% | 33% | 34% | 89% | 89% |
| 3b vit d2 pretrained | 85% | 85% | 73% | 73% | 29% | 29% | 90% | 91% |
| 3c vit d4 pretrained | 83% | 84% | 71% | 74% | 28% | 27% | 89% | 90% |
| 4 causal d8 pretrained | 82% | 85% | 79% | 80% | 24% | 29% | 89% | 90% |
| 5 causal d8 random | 86% | 86% | 78% | 72% | 24% | 24% | 5% | 31% |
| 6 upconv | 87% | 87% | 68% | 76% | 25% | 25% | 87% | 90% |

### Normals flagged (target 5%)

| run | mse mean (40) | mse mean (100) | mse peak (40) | mse peak (100) | ssim mean (40) | ssim mean (100) | ssim peak (40) | ssim peak (100) |
|---|---|---|---|---|---|---|---|---|
| 0 vit zero-shot | <1% | <1% | 5% | 5% | <1% | <1% | 5% | 5% |
| 0c causal zero-shot | 3% | 3% | 4% | 4% | <1% | <1% | 4% | 4% |
| 1 vit d8 pretrained | <1% | <1% | 4% | 4% | <1% | <1% | 6% | 4% |
| 2 vit d8 random | 2% | 2% | 5% | 4% | 1% | <1% | 4% | 3% |
| 3a vit d1 pretrained | 2% | 1% | 5% | 4% | <1% | <1% | 7% | 5% |
| 3b vit d2 pretrained | 1% | 1% | 4% | 3% | <1% | <1% | 7% | 5% |
| 3c vit d4 pretrained | <1% | 1% | 4% | 3% | <1% | <1% | 4% | 4% |
| 4 causal d8 pretrained | <1% | <1% | 4% | 4% | <1% | <1% | 4% | 2% |
| 5 causal d8 random | 2% | 1% | 5% | 2% | <1% | <1% | 4% | 3% |
| 6 upconv | 2% | 1% | 3% | 3% | <1% | <1% | 6% | 7% |

### Thresholds (95th percentile of val normals)

| run | mse mean (40) | mse mean (100) | mse peak (40) | mse peak (100) | ssim mean (40) | ssim mean (100) | ssim peak (40) | ssim peak (100) |
|---|---|---|---|---|---|---|---|---|
| 0 vit zero-shot | 0.0142 | 0.0142 | 0.1347 | 0.1347 | 0.4980 | 0.4980 | 0.9421 | 0.9421 |
| 0c causal zero-shot | 0.0217 | 0.0217 | 0.1911 | 0.1911 | 0.5853 | 0.5853 | 1.0461 | 1.0461 |
| 1 vit d8 pretrained | 0.0124 | 0.0124 | 0.1238 | 0.1255 | 0.5107 | 0.5138 | 0.9435 | 0.9413 |
| 2 vit d8 random | 0.0218 | 0.0161 | 0.1851 | 0.1640 | 0.6701 | 0.6038 | 1.0858 | 1.0141 |
| 3a vit d1 pretrained | 0.0156 | 0.0155 | 0.1489 | 0.1451 | 0.5513 | 0.5490 | 0.9682 | 0.9707 |
| 3b vit d2 pretrained | 0.0143 | 0.0141 | 0.1423 | 0.1439 | 0.5423 | 0.5390 | 0.9559 | 0.9520 |
| 3c vit d4 pretrained | 0.0136 | 0.0134 | 0.1371 | 0.1320 | 0.5294 | 0.5405 | 0.9527 | 0.9521 |
| 4 causal d8 pretrained | 0.0133 | 0.0131 | 0.1250 | 0.1286 | 0.5216 | 0.5204 | 0.9448 | 0.9436 |
| 5 causal d8 random | 0.0196 | 0.0167 | 0.1916 | 0.1736 | 0.6622 | 0.6186 | 1.0883 | 1.0060 |
| 6 upconv | 0.0161 | 0.0155 | 0.1658 | 0.1544 | 0.5948 | 0.5840 | 0.9839 | 0.9725 |

### Training

| run | stopped (40) | best epoch (40) | best val (40) | stopped (100) | best epoch (100) | best val (100) | still improving at 100 |
|---|---|---|---|---|---|---|---|
| 1 vit d8 pretrained | 32 | 27 | 0.0844 | 53 | 43 | 0.0826 | no |
| 2 vit d8 random | 40 | 40 | 0.1622 | 100 | 96 | 0.1222 | yes |
| 3a vit d1 pretrained | 40 | 40 | 0.1249 | 100 | 97 | 0.1175 | yes |
| 3b vit d2 pretrained | 37 | 32 | 0.1054 | 100 | 97 | 0.0996 | yes |
| 3c vit d4 pretrained | 40 | 38 | 0.0961 | 66 | 56 | 0.0933 | no |
| 4 causal d8 pretrained | 23 | 18 | 0.0931 | 94 | 84 | 0.0884 | no |
| 5 causal d8 random | 40 | 39 | 0.1502 | 100 | 99 | 0.1237 | yes |
| 6 upconv | 39 | 34 | 0.1301 | 66 | 56 | 0.1202 | no |

"Still improving" means the best epoch was within the last 5 epochs before stopping.

## Observations

**1. The synthetic defects are too easy to rank decoders.** Every trained row scores between 0.983 and
0.989 MSE-mean AUROC, and even the untrained zero-shot decoder gets 0.979. With 241 test balls and
one seed, gaps of about 0.005 are within noise. The tuned conv autoencoder (`best.pt`, [`AUTOENCODER.md`](AUTOENCODER.md)) reaches
0.983 mean / 0.978 peak on the same defects. The best ViTMAE runs match its peak score (0.978) and
improve the mean by only 0.006. On these defects, the pretrained transformer gives no clear advantage
over a small conv AE.

**2. AUROC and the threshold metrics disagree for the mean scores.** `ssim mean` has an AUROC around
0.94 but catches only 24–34%, and `mse mean` flags 3% or fewer of normals instead of 5%. For the mean
scores, normal test balls score lower than normal val balls, so the val threshold sits too high on
test. It rarely raises a false alarm, but it misses defects it could have caught. The peak scores
transfer much better (2–7% flagged). A likely cause is a val/test difference in source mix: 84% of
val crops come from the Roboflow dataset vs 69% of test crops (golf-ball-detection: 12% vs 23%).
Ball coverage is not the difference: averaged over each split, the ball covers 57% of a val crop and
60% of a test crop. (The 0.56/0.46 printed by the golf/dataset.py self-check is the first image of
each split only.) We haven't confirmed the cause. The lesson is that a high AUROC doesn't guarantee a good operating point,
so report both.

**3. Pretrained decoder weights matter most for SSIM.** Random-init decoders (rows 2, 5) match the
pretrained ones on MSE, but at 40 epochs they reach only 0.84 SSIM-peak AUROC and catch 5–7%.
Their thresholds are above 1.0, meaning at least 5% of normal val balls had a patch with roughly
inverted structure. At 100 epochs this improves (0.94 AUROC, 17–31% caught) but stays far behind the
pretrained rows (about 90% caught). The zero-shot causal row (0c) fails the same way (threshold
1.05, 9% caught): it uses bidirectional weights under an attention mask they weren't trained for.

**4. Longer training lowered val loss for every row but changed detection only for random init.**
Random-init rows gained up to 0.1 SSIM-peak AUROC. The pretrained rows moved by 0.000–0.012, which is
mostly noise. Rows 2, 3a, 3b and 5 were still improving at epoch 100. For the rows that early-stopped
in the first grid, patience was the real limit, not the epoch cap: with patience 10, row 4 trained
to epoch 94 (best at 84) instead of stopping at 23.

**5. Decoder depth and attention type make little difference here.** Depth 1, 2, 4 and 8 (rows 3a–c
and 1) all land within 0.002 on MSE mean, even though d1 has 6× fewer parameters than d8.
Prefix-causal and bidirectional (row 4 vs 1) are tied on MSE and nearly tied on SSIM peak (0.978 vs
0.967 at ep100). The upconv decoder (row 6, randomly initialized) is a little behind the pretrained
transformers on peaks, but well ahead of the random-init transformers on SSIM peak. Row 4 at ep100
(causal, pretrained) has the best numbers overall (0.989 / 0.978 / 0.953 / 0.978), but per
observation 1, that's not a significant win.

**6. SSIM peak is not informative on these defects.** An *untrained*, randomly initialized conv AE
already reaches 0.987 SSIM-peak AUROC ([`VITMAE.md`](VITMAE.md) caveat), because the flat black chunks have no local
variance and SSIM punishes that heavily, whatever the reconstruction. Every ViTMAE run is below that
floor. SSIM-peak differences between rows say more about how each decoder handles the artificial
chunks than about anomaly detection.

**7. The evaluation is deterministic.** The zero-shot rows give identical numbers in both grids. The
masks, the model and the defects (apart from the scuff grain, see caveats) are fixed, so differences
between trained rows come from training, not from evaluation randomness.

## Ablation not run: ViTMAE-L from scratch

The cleanest test of pretraining would train the same model, encoder and decoder, from random init on
our data alone. We didn't run it, because our dataset is far too small for that architecture:

- The model has about **330M parameters** (encoder 303M, decoder 26M), and we have **2,088 training
  balls**. MAE pretrains this encoder on ImageNet (1.28M images) for hundreds of epochs, and ViTs lack
  the local-structure bias that lets CNNs learn from small datasets.
- A poor result would be uninformative. It couldn't separate "no pretraining" from "far too big for the
  data", so it wouldn't tell us what pretraining contributes.

Rows 2 and 5 are a partial version: random decoder, but still the pretrained encoder.

**What these experiments show instead is transfer to a new domain.** The encoder learned from
ImageNet, never saw a golf ball and stays frozen in every run. It still works here:

- Zero-shot, with no training at all, it reaches 0.979 MSE-mean AUROC (row 0).
- Training only the decoder brings it to 0.983–0.989.
- That matches the conv AE trained entirely on our data (0.983, observation 1).

So pretrained ImageNet features carry over to golf ball crops well enough to equal a domain-specific
model, without training the encoder. On these synthetic defects they don't clearly beat it.

## Caveats

- **Synthetic defects only.** They're heavy and easy to see (observations 1 and 6). Real damage is
  subtler, and these rankings may not hold for it.
- **One seed per run; 241 test balls.** No error bars. Treat gaps under about 0.005 AUROC as ties.
- **Test was used for comparison.** Each run selected its checkpoint on val loss only, but 20 runs
  are compared here on test, so the best row's number is slightly optimistic. A fair final result would
  pick the decoder on a defect set built from val (`Defective(val)`, an `evaluate.py` change) and report
  test once.
- **Heavy-defect scuff grain is unseeded.** `add_defect` draws scuff noise with `torch.randn`
  without a seed, so the patches land in the same place every run but their pixels vary, and
  heavy-set AUROCs can jitter slightly between evaluations. (Dataset code, owned by its author;
  not changed here.)

## Reproduce

```bash
uv run scripts/vitmae/run_grid.py                                                  # 40 epochs, patience 5
uv run scripts/vitmae/run_grid.py --tag ep100 -- --epochs 100 --patience 10        # 100 epochs, patience 10
uv run scripts/vitmae/grid_results.py [--field caught|flagged|threshold]          # tables from wandb
```

Runs are in the team wandb project `golf-ball-defect-detection`, group `vitmae-grid`. The ep100 runs
have the `ep100` tag and a `-ep100` suffix.

The trained decoders behind every row (all 16 files, 40 and 100 epochs) are in the team's Hugging Face org:
[`golf-ball-defect-detection/golf-vitmae-decoders`](https://huggingface.co/golf-ball-defect-detection/golf-vitmae-decoders). Re-score any of them without retraining:

```bash
uv run scripts/vitmae/hf_checkpoints.py pull --pattern "mae_causal_d8_pretrained_ep100.pt"
uv run scripts/evaluate.py checkpoints/mae_causal_d8_pretrained_ep100.pt --mae
```
