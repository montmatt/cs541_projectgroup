# Real-defect results: the web test set

Models that reach 0.95–0.99 AUROC on synthetic defects score 0.74–0.85 on real damaged balls
from the web (the paper's headline scores). The best score is PatchCore's anomaly-map mean:
**0.923 AUROC, catching 69% of defects at 6% false alarms**, significantly ahead of every other
score.

## Setup

- **Test set**: `data/cleaned_final/web-test-set.ndjson`, 275 verified crops: 104 defective
  (85 images: broken, cracked, split, scuffed, dirty, muddy, worn) and 171 normal (150 images,
  mostly plain, some with ordinary brand text). Balls with excessive logos and prints were
  excluded because prints weren't explicitly included in the training data.
- **Scores**: MSE or 1 − SSIM, each as the ball mean or the peak of the 9×9-blurred map; for
  PatchCore, anomalib's ball score plus the mean and peak of its anomaly map.
- **Threshold (web-calibrated)**: the paper sets the threshold at the 95th percentile of the
  normal *validation* crops. Web photos (sharp product shots) score lower than those blurrier
  crops, so that threshold sat too high and no model caught more than 28% of defects. Here the
  threshold is instead the 95th percentile of a random half of the normal *web* balls, with false
  alarms measured on the other half, averaged over 200 splits. No defective ball is used to set it.
- **95% CI**: bootstrap over balls, resampling each class.

| Model | What it is |
|---|---|
| `patchcore` | anomalib 2.8.0, WRN-50-2 layer2+3, 256 px, 1% coreset (streaming, fits 8 GB). Synthetic AUROC 0.986, matching the paper |
| `vitmae-zero-shot` | Frozen ViTMAE-L, released decoder, no golf-ball training |
| `vitmae-causal-d8` / `vitmae-vit-d8` | Trained decoders (prefix-causal / bidirectional), 8 blocks, 100 epochs |
| `small-ae` | The sweep's best conv autoencoder |
| `untrained-ae` | Same architecture, random weights. A floor |
| `image-stats` | No model: darkness, pixel std, Laplacian energy |

## Results

| Model | Score | Web AUROC | 95% CI | Caught | Flagged | Synthetic AUROC |
|---|---|---:|---:|---:|---:|---:|
| patchcore | **map mean** | **0.923** | 0.89–0.95 | **69%** | 6% | 0.967 |
| patchcore | map peak | 0.863 | 0.82–0.91 | 18% | 6% | 0.987 |
| patchcore | patchcore | 0.845 | 0.80–0.89 | 13% | 6% | 0.986 |
| vitmae-vit-d8 | ssim mean | 0.868 | 0.82–0.91 | 60% | 6% | 0.952 |
| vitmae-vit-d8 | mse mean | 0.851 | 0.81–0.89 | 39% | 6% | 0.989 |
| vitmae-vit-d8 | ssim peak | 0.813 | 0.76–0.86 | 34% | 6% | 0.968 |
| vitmae-vit-d8 | mse peak | 0.763 | 0.71–0.82 | 12% | 6% | 0.978 |
| vitmae-causal-d8 | ssim mean | 0.858 | 0.81–0.90 | 59% | 6% | 0.953 |
| vitmae-causal-d8 | mse mean | 0.850 | 0.80–0.89 | 41% | 6% | 0.989 |
| vitmae-causal-d8 | ssim peak | 0.798 | 0.74–0.85 | 32% | 6% | 0.978 |
| vitmae-causal-d8 | mse peak | 0.768 | 0.71–0.82 | 11% | 6% | 0.977 |
| vitmae-zero-shot | ssim mean | 0.864 | 0.82–0.91 | 61% | 6% | 0.924 |
| vitmae-zero-shot | mse mean | 0.826 | 0.77–0.88 | 36% | 6% | 0.978 |
| vitmae-zero-shot | ssim peak | 0.789 | 0.73–0.84 | 35% | 6% | 0.953 |
| vitmae-zero-shot | mse peak | 0.743 | 0.69–0.80 | 10% | 6% | 0.950 |
| small-ae | mse mean | 0.820 | 0.77–0.87 | 36% | 6% | 0.983 |
| small-ae | ssim mean | 0.796 | 0.74–0.85 | 39% | 6% | 0.914 |
| small-ae | mse peak | 0.758 | 0.70–0.81 | 8% | 6% | 0.978 |
| small-ae | ssim peak | 0.670 | 0.60–0.73 | 4% | 6% | 0.781 |
| untrained-ae | ssim mean | 0.792 | 0.74–0.85 | 44% | 6% | 0.861 |
| untrained-ae | ssim peak | 0.757 | 0.70–0.81 | 2% | 6% | 0.982 |
| untrained-ae | mse peak | 0.369 | 0.30–0.44 | 8% | 6% | 0.561 |
| untrained-ae | mse mean | 0.308 | 0.25–0.37 | 0% | 6% | 0.643 |
| image-stats | laplacian energy | 0.775 | 0.72–0.83 | 25% | 6% | 0.990 |
| image-stats | darkness | 0.735 | 0.68–0.80 | 22% | 6% | 0.740 |
| image-stats | std | 0.606 | 0.53–0.68 | 16% | 6% | 0.861 |

*Caught* / *flagged*: share of defective / normal web balls above the web-calibrated threshold.

## Findings

1. **PatchCore's map mean is best, and significantly so.** On the same balls (paired
   bootstrap) it beats the ViTMAE SSIM means by 0.056 (95% CI +0.011 to +0.104), the trained
   ViTMAE MSE mean by 0.072 and the small AE by 0.103. Other differences are within noise.
2. **Mean scores, not peaks.** Mean scores catch 36–69% at 6% false alarms; MSE peaks catch only
   8–12%, because a few normal balls with brand text have high peaks.
3. **SSIM is not learned.** The untrained AE matches the trained one on SSIM (0.792 vs 0.796
   mean); only MSE depends on training (0.308 untrained vs 0.820 trained).
4. **Training the ViTMAE decoder barely helps.** Zero-shot 0.826 → trained 0.850/0.851 MSE mean;
   SSIM mean unchanged. Causal and bidirectional decoders perform the same.
5. **Image statistics come close.** Laplacian energy alone gets 0.775 (and 0.990 on synthetic,
   which is why every method tied there).
6. **Failure cases.** Top false alarms are balls with brand names and stripes; missed defects
   include faint scuffs but also some clearly visible cracks and worn covers.

![small AE, MSE mean: top = 10 highest-scored normal balls, bottom = 10 lowest-scored defective](../results/web_test/small-ae_mse-mean_examples.png)

*Small AE, MSE mean. Top: highest-scored normals. Bottom: lowest-scored defects.*

![PatchCore map mean: same layout](../results/web_test/patchcore_map-mean_examples.png)

*PatchCore map mean, same layout.*

## Caveats

- Web crops are stock and product photos (studio lighting, watermarks, some loose boxes).
- Grayscale discards mud and grass-stain color.
- The calibrated threshold comes from ~85 normal balls per split, so it is somewhat noisy.

## Reproduce

```bash
uv run scripts/vitmae/hf_checkpoints.py pull --pattern "mae_*_d8_pretrained_ep100.pt"   # needs a read token
uv run scripts/web_test/score_models.py
uv run --with anomalib==2.8.0 --with timm --with torchvision scripts/web_test/score_patchcore.py   # ~8 min
uv run scripts/web_test/tables.py      # full tables (incl. validation-threshold columns) -> results/web_test/tables.md
uv run scripts/web_test/tables.py --examples small-ae "mse mean"
```
