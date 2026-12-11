# Conv autoencoder baseline and sweep

[`scripts/autoencoder/train.py`](../scripts/autoencoder/train.py) trains the autoencoder defined in [`golf/model.py`](../golf/model.py): convolutional autoencoder (4 strided-conv layers down to 8×8×256, linear bottleneck of size `z`, mirrored transposed-conv decoder, sigmoid output) trained on normal balls only. Loss is MSE over ball pixels (inside the mask), normalized by ball area. Adam, lr 1e-3, early stopping on validation loss; the best model is saved to `checkpoints/ae_z<z>.pt` (gitignored).

```bash
uv run scripts/autoencoder/train.py --z 128 --epochs 50 --patience 5
```

**Evaluation.** No real damaged balls exist yet, so the test set is the normal test balls vs. the same balls with synthetic scratches/scuffs (`Defective` in `golf/dataset.py`; now heavy damage — scratches, cracks, gouges, scuff patches and broken-off chunks — preview with `uv run -m golf.dataset --preview defects_preview.png`). Two anomaly scores per image: *mean* (average error over the ball) and *peak* (max of the 9×9-blurred error map, better for small defects). Thresholds are the 95th percentile of validation scores (normal only, so about 5% false alarms). [`golf/metrics.py`](../golf/metrics.py) holds this evaluation; [`scripts/evaluate.py`](../scripts/evaluate.py) scores any saved checkpoint: `uv run scripts/evaluate.py <ckpt> --z 128 [--base --norm --act]`.

The first baseline (`z=128`, 0.713 mean AUROC) was measured with milder synthetic defects than the current heavy ones, so it is not comparable and is not reported here. Not yet tried with `train.py`: other bottleneck sizes, more patience.

## Hyperparameter sweep

[`scripts/autoencoder/sweep.py`](../scripts/autoencoder/sweep.py) runs a [Weights & Biases](https://wandb.ai) Bayesian sweep (project `golf-ball-defect-detection`) over bottleneck size, base channels, normalization, activation, loss (MSE/L1), learning rate, weight decay, batch size and augmentation, minimizing masked MSE on the (all-normal) validation set. Runs stop early via Hyperband; each saves its best weights to `checkpoints/sweep/<run_id>.pt` (gitignored).

```bash
wandb login                                  # once
uv run scripts/autoencoder/sweep.py -n 30                # new sweep, 30 trials
uv run scripts/autoencoder/sweep.py --sweep <id> -n 20   # join an existing sweep from any machine
```

Low validation loss means good reconstruction, not necessarily good defect detection, so evaluate the best few runs with `scripts/evaluate.py` using that run's `latent`/`base`/`norm`/`act`.

## Best hyperparameters so far

Saved in [`scripts/autoencoder/best_config.json`](../scripts/autoencoder/best_config.json): wandb sweep `xb8exdu5`, run `0rfyew3h` (`revived-sweep-11`), 14M parameters, val loss 0.00534. Weights are in `checkpoints/best.pt` (gitignored, not shared through git).

| z | base | norm | act | loss | lr | weight decay | batch | augment | epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 64 | none | leaky ReLU | MSE | 5.7e-4 | 1.8e-5 | 32 | yes | 40 |

Test result on the heavy synthetic defects: mean-error AUROC 0.983 (about 84% of defects caught at 2% false alarms), peak-error AUROC 0.978 (about 85% caught at 5%). Reproduce with `uv run scripts/evaluate.py checkpoints/best.pt --config scripts/autoencoder/best_config.json`. `scripts/autoencoder/train.py` can't retrain this config yet (it lacks AdamW, the cosine schedule and most of these flags).
