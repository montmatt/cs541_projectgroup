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

Web test set: 84 defective vs 104 normal balls (caught / flagged at the threshold = 95th percentile of the 402 normal val balls). Synthetic: 241 normal test balls vs their Defective copies.
