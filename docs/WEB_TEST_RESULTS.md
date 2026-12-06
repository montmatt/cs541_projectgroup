# Real-defect results: the web test set

On real damaged balls from the web, all models score below their synthetic results. On the
synthetic defects they reach 0.95–0.99 AUROC. On the web test set the paper's headline scores
reach **0.70–0.82**, and no model catches more than 29% of real defects at the validation
threshold. The best score is PatchCore's anomaly-map mean (0.905). The SSIM scores are not
learned: an untrained autoencoder gets the same SSIM AUROC as the trained one. Two plain image
statistics with no model (darkness, edge content) come within about 0.06 of the small AE.

## Setup

- **Test set**: `data/cleaned_final/web-test-set.ndjson`, 188 verified crops: 84 defective
  (68 images: broken, cracked, scuffed, dirty, muddy) and 104 normal (81 images). The normal
  balls are mostly plain; some carry ordinary brand text (Titleist, Callaway, TaylorMade), play
  numbers or alignment lines.
- **Excluded: balls with excessive logos and prints.** Prints were not explicitly included in
  the training data, so for these models a large print is out of distribution, just as damage
  is. Scoring such balls would test whether a model has seen prints, not whether it can detect
  damage.
- **Scores**: as in the paper. MSE or 1 − SSIM, each as the ball mean or the peak of the
  9×9-blurred map. For PatchCore: anomalib's ball score, plus the mean and peak of its anomaly
  map.
- **Threshold** for *caught* / *flagged*: 95th percentile of the 402 normal val balls (aims at 5%
  false alarms), the same rule as the paper.
- **95% CI**: bootstrap over balls, resampling each class (1,000 draws).
- **Models** were chosen before any web scores were computed: one per approach from the paper's
  Table 2, plus two controls.

| Name | What it is |
|---|---|
| `patchcore` | PatchCore, anomalib 2.8.0: WRN-50-2 layer2+3, 256 px, 1% coreset, 9 neighbours. The memory bank is built in a streaming way to fit in 8 GB (see `score_patchcore.py`). It reproduces the paper's synthetic AUROC: 0.986 vs 0.985 |
| `vitmae-zero-shot` | Frozen ViTMAE-L with the released decoder, no golf-ball training |
| `vitmae-causal-d8` | The paper's "ViTMAE best" (prefix-causal, 8 blocks, pretrained init, 100 epochs). **Not run yet**, see below |
| `vitmae-vit-d8` | Bidirectional, 8 blocks, pretrained, 100 epochs: lowest val loss of the grid. **Not run yet** |
| `small-ae` | The sweep's best conv autoencoder (`checkpoints/best.pt`, `configs/best.json`) |
| `untrained-ae` | Same architecture, random weights (seed 0). A floor |
| `image-stats` | No model: ball darkness (1 − mean), pixel std, Laplacian energy |

## Main comparison

Same columns as the paper's Table 2: MSE mean and peak for the reconstruction models,
PatchCore's ball score. Caught / flagged are for the peak score, or PatchCore's score.

| Model | Synthetic AUROC (mean / peak) | **Web AUROC (mean / peak)** | Web caught / flagged |
|---|---|---|---|
| PatchCore | 0.986 | **0.822** | 6% / 8% |
| ViTMAE zero-shot | 0.978 / 0.950 | **0.817 / 0.701** | 11% / 9% |
| Small AE | 0.983 / 0.978 | **0.801 / 0.713** | 14% / 15% |
| Untrained AE | 0.643 / 0.561 | 0.320 / 0.422 | 8% / 3% |
| Ball darkness (no model) | 0.740 | 0.739 | 4% / 0% |
| Laplacian energy (no model) | 0.990 | 0.735 | 23% / 7% |

## All scores

| Model | Score | Web AUROC | 95% CI | Caught | Flagged | Synthetic AUROC |
|---|---|---:|---:|---:|---:|---:|
| image-stats | darkness | 0.739 | 0.66–0.81 | 4% | 0% | 0.740 |
| image-stats | std | 0.628 | 0.54–0.71 | 2% | 2% | 0.861 |
| image-stats | laplacian energy | 0.735 | 0.66–0.80 | 23% | 7% | 0.990 |
| patchcore | patchcore | 0.822 | 0.76–0.89 | 6% | 8% | 0.986 |
| patchcore | map mean | 0.905 | 0.86–0.95 | 12% | 2% | 0.967 |
| patchcore | map peak | 0.838 | 0.78–0.90 | 6% | 7% | 0.987 |
| vitmae-zero-shot | mse mean | 0.817 | 0.75–0.88 | 20% | 1% | 0.978 |
| vitmae-zero-shot | mse peak | 0.701 | 0.62–0.78 | 11% | 9% | 0.950 |
| vitmae-zero-shot | ssim mean | 0.871 | 0.82–0.92 | 24% | 0% | 0.924 |
| vitmae-zero-shot | ssim peak | 0.776 | 0.71–0.84 | 26% | 5% | 0.953 |
| small-ae | mse mean | 0.801 | 0.74–0.86 | 25% | 3% | 0.983 |
| small-ae | mse peak | 0.713 | 0.64–0.79 | 14% | 15% | 0.978 |
| small-ae | ssim mean | 0.809 | 0.74–0.87 | 29% | 2% | 0.914 |
| small-ae | ssim peak | 0.688 | 0.61–0.76 | 10% | 6% | 0.781 |
| untrained-ae | mse mean | 0.320 | 0.24–0.40 | 0% | 3% | 0.643 |
| untrained-ae | mse peak | 0.422 | 0.34–0.51 | 8% | 3% | 0.561 |
| untrained-ae | ssim mean | 0.822 | 0.76–0.88 | 19% | 0% | 0.861 |
| untrained-ae | ssim peak | 0.710 | 0.63–0.78 | 15% | 12% | 0.982 |

84 defective vs 104 normal web balls. *Caught* / *flagged*: share of defective / normal web
balls above the validation threshold.

## Findings

**1. Real damage is much harder than the synthetic damage.** The headline scores fall from
0.95–0.99 to 0.70–0.82, and the CIs are about ±0.06–0.08, so most model differences sit inside
the noise. PatchCore's map mean is the best score (0.905, CI 0.86–0.95); its interval clears the
small AE's (0.74–0.86).

**2. The validation threshold does not fit web photos.** At the threshold set on the validation
balls, the models flag 0–15% of normal web balls but catch only 6–29% of defects. The web photos
(product shots, sharp close-ups) sit in a different score range than the training crops, so a
usable detector would need a threshold calibrated on photos like these.

**3. Only the MSE scores are learned; the SSIM scores are not.** The untrained autoencoder
matches or beats the trained one on SSIM: 0.822 vs 0.809 for the mean, 0.710 vs 0.688 for the
peak. So SSIM here measures image texture, not a learned model of a normal ball. On MSE,
training is what counts: 0.320 untrained vs 0.801 trained (MSE mean).

**4. Simple image statistics come close.** Ball darkness (0.739; dirty and muddy balls are
darker) and Laplacian energy (0.735, edge content inside the ball) need no model. Both beat
every MSE peak score and sit 0.06 below the small AE's MSE mean. On the synthetic set, Laplacian
energy alone gets 0.990, which is why every method tied near the ceiling there.

**5. Pretraining helps a little, at most.** Zero-shot ViTMAE, never trained on golf balls,
matches the small AE on MSE mean (0.817 vs 0.801). PatchCore's map mean is the best score. The
trained ViTMAE decoders are not in yet.

**6. Ordinary brand text is still the top false alarm.** Even without the heavily printed
balls, the normal balls scored highest by both the small AE and PatchCore are ones with brand
names, numbers and stripes. The defects they miss are small chips, faint cracks and light scuffs.

![small AE, MSE mean: top row = the 10 normal web balls scored highest; bottom row = the 10 defective balls scored lowest](../results/web_test/small-ae_mse-mean_examples.png)

*Small AE, MSE mean. Top: the 10 highest-scored normal balls. Bottom: the 10 lowest-scored
defective balls.*

![PatchCore map mean: same layout](../results/web_test/patchcore_map-mean_examples.png)

*PatchCore map mean, same layout.*

## Caveats

- **Domain shift beyond defects.** The web crops are product and stock photos: studio lighting,
  some watermarks (e.g. stock-photo text on several defective balls), loose boxes around small
  balls.
- **Grayscale** discards mud and grass-stain color, which is likely the easiest real cue.
- **PatchCore** here uses a 1% coreset (the paper's text). The teammate's
  `patchcore-implementation` script defaults to 10%. The bank is the same k-center-greedy
  algorithm on anomalib's sparse projection, computed in two passes, so its random draws differ
  from anomalib's own run.

## Not run yet: trained ViTMAE decoders

`vitmae-causal-d8` and `vitmae-vit-d8` need the private Hugging Face repo
`golf-ball-defect-detection/golf-vitmae-decoders`. Once your account has access:

```bash
uv run scripts/vitmae/hf_checkpoints.py pull --pattern "mae_*_d8_pretrained_ep100.pt"
uv run scripts/web_test/score_models.py --only vitmae-causal-d8 vitmae-vit-d8
uv run scripts/web_test/tables.py
```

## Reproduce

```bash
uv run scripts/web_test/score_models.py           # small/untrained AE, ViTMAE, image stats -> results/web_test/*.csv
uv run --with anomalib==2.8.0 --with timm --with torchvision scripts/web_test/score_patchcore.py   # ~10 min on an M-series Mac
uv run scripts/web_test/tables.py                 # tables -> results/web_test/tables.md
uv run scripts/web_test/tables.py --examples small-ae "mse mean"
uv run scripts/evaluate.py <ckpt> [--mae] --web   # one checkpoint, printed like the synthetic evaluation
```

`results/web_test/<model>.csv` has every ball's scores: val, synthetic test (normal and
defective), and web, with the web crop file and its `defect` label.
