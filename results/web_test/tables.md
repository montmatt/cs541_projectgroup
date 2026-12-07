| Model | Score | Web AUROC | 95% CI | Caught | Flagged | Caught (web-cal.) | Flagged (web-cal.) | Synthetic AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| image-stats | darkness | 0.735 | 0.68–0.80 | 6% | 0% | 22% | 6% | 0.740 |
| image-stats | std | 0.606 | 0.53–0.68 | 3% | 2% | 16% | 6% | 0.861 |
| image-stats | laplacian energy | 0.775 | 0.72–0.83 | 19% | 4% | 25% | 6% | 0.990 |
| patchcore | patchcore | 0.845 | 0.80–0.89 | 7% | 5% | 13% | 6% | 0.986 |
| patchcore | map mean | 0.923 | 0.89–0.95 | 12% | 1% | 69% | 6% | 0.967 |
| patchcore | map peak | 0.863 | 0.82–0.91 | 7% | 4% | 18% | 6% | 0.987 |
| vitmae-zero-shot | mse mean | 0.826 | 0.77–0.88 | 17% | 1% | 36% | 6% | 0.978 |
| vitmae-zero-shot | mse peak | 0.743 | 0.69–0.80 | 10% | 5% | 10% | 6% | 0.950 |
| vitmae-zero-shot | ssim mean | 0.864 | 0.82–0.91 | 22% | 0% | 61% | 6% | 0.924 |
| vitmae-zero-shot | ssim peak | 0.789 | 0.73–0.84 | 21% | 3% | 35% | 6% | 0.953 |
| vitmae-causal-d8 | mse mean | 0.850 | 0.80–0.89 | 23% | 1% | 41% | 6% | 0.989 |
| vitmae-causal-d8 | mse peak | 0.768 | 0.71–0.82 | 12% | 6% | 11% | 6% | 0.977 |
| vitmae-causal-d8 | ssim mean | 0.858 | 0.81–0.90 | 22% | 0% | 59% | 6% | 0.953 |
| vitmae-causal-d8 | ssim peak | 0.798 | 0.74–0.85 | 28% | 4% | 32% | 6% | 0.978 |
| vitmae-vit-d8 | mse mean | 0.851 | 0.81–0.89 | 23% | 1% | 39% | 6% | 0.989 |
| vitmae-vit-d8 | mse peak | 0.763 | 0.71–0.82 | 12% | 5% | 12% | 6% | 0.978 |
| vitmae-vit-d8 | ssim mean | 0.868 | 0.82–0.91 | 20% | 0% | 60% | 6% | 0.952 |
| vitmae-vit-d8 | ssim peak | 0.813 | 0.76–0.86 | 25% | 4% | 34% | 6% | 0.968 |
| small-ae | mse mean | 0.820 | 0.77–0.87 | 23% | 2% | 36% | 6% | 0.983 |
| small-ae | mse peak | 0.758 | 0.70–0.81 | 13% | 10% | 8% | 6% | 0.978 |
| small-ae | ssim mean | 0.796 | 0.74–0.85 | 26% | 2% | 39% | 6% | 0.914 |
| small-ae | ssim peak | 0.670 | 0.60–0.73 | 12% | 9% | 4% | 6% | 0.781 |
| untrained-ae | mse mean | 0.308 | 0.25–0.37 | 0% | 3% | 0% | 6% | 0.643 |
| untrained-ae | mse peak | 0.369 | 0.30–0.44 | 7% | 4% | 8% | 6% | 0.561 |
| untrained-ae | ssim mean | 0.792 | 0.74–0.85 | 19% | 1% | 44% | 6% | 0.861 |
| untrained-ae | ssim peak | 0.757 | 0.70–0.81 | 13% | 10% | 2% | 6% | 0.982 |

Web test set: 104 defective vs 171 normal balls (caught / flagged at the threshold = 95th percentile of the 402 normal val balls). Web-cal.: threshold = 95th percentile of a random half of the web normals, flagged measured on the other half, mean of 200 splits. Synthetic: 241 normal test balls vs their Defective copies.
