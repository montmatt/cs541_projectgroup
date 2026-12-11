# Pretrained ViTMAE + new decoders

Built on **MAE**: Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár and Ross Girshick, *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022, pp. 16000–16009 ([arXiv:2111.06377](https://arxiv.org/abs/2111.06377)). MAE pretrains a ViT by hiding 75% of the image patches; the encoder sees only the visible patches, and a lightweight decoder reconstructs the hidden ones from the encoder's tokens plus mask tokens.

[`golf/vitmae.py`](../golf/vitmae.py) ports Meta's [MAE](https://github.com/facebookresearch/mae) (CC-BY-NC 4.0) without timm and loads the official **ViT-Large** checkpoint `mae_visualize_vit_large.pth` (encoder + pixel decoder; downloaded to `checkpoints/` on first use, 1.3 GB). The encoder stays frozen; only a decoder is trained. Crops are upsampled to 224×224, repeated to 3 channels and ImageNet-normalized. Decoders:

- `vit`: the original bidirectional transformer decoder (8 blocks), pretrained or random, any depth (pretrained uses the first *d* blocks)
- `causal`: the same blocks with **prefix-causal** attention. Visible tokens attend to each other; masked tokens, in raster order, attend to all visible tokens and earlier masked ones.
- `upconv`: tokens on the 14×14 grid → 2 residual conv blocks → 4 transposed convs → 224×224

Training loss is MAE's masked-patch MSE restricted to ball pixels. For scoring, each image is reconstructed with 4 fixed complementary masks, so every patch is predicted from context (`--eval-mask keep` keeps ¼ visible per pass, as in training; `hide` hides ¼). Reconstructions then go through `golf/metrics.py`, which reports **MSE and SSIM** (1 − SSIM) scores, each as a mean and a peak.

```bash
uv run -m golf.vitmae                                                        # self-check: weights, decoders, device step timing
uv run scripts/vitmae/train_mae.py --decoder vit --zero-shot                 # original decoder, no training
uv run scripts/vitmae/train_mae.py --decoder vit --init pretrained [--depth 4]
uv run scripts/vitmae/train_mae.py --decoder causal --init random
uv run scripts/vitmae/train_mae.py --decoder upconv
uv run scripts/vitmae/hf_checkpoints.py pull                                 # trained decoders from Hugging Face -> checkpoints/
uv run scripts/evaluate.py checkpoints/mae_vit_d8_pretrained.pt --mae
uv run scripts/evaluate.py [<decoder ckpt>] --mae --preview mae_preview.png  # + grid: balls / recon / defective / recon
uv run scripts/vitmae/run_grid.py [--dry-run] [--only 1 4]                   # the whole experiment grid, resumable
uv run scripts/vitmae/run_grid.py --tag ep100 --only 2 -- --epochs 100       # rerun rows with other settings
uv run scripts/vitmae/grid_results.py [--field caught]                       # markdown results tables from wandb
uv run scripts/vitmae/hf_checkpoints.py push [--dir D] [--dry-run]           # upload decoders to Hugging Face
uv run scripts/vitmae/hf_checkpoints.py pull [--pattern "*_ep100.pt"]        # download trained decoders
```

Every run logs to the team wandb project (group `vitmae-grid`). Saved decoders are `checkpoints/mae_<decoder>_d<depth>_<init>[_<tag>].pt` (decoder weights + config, about 0.1 GB) and are published on Hugging Face, see [`HF_CHECKPOINTS.md`](HF_CHECKPOINTS.md). Runs on CUDA (bf16), MPS and CPU. On an M2 MacBook Air (16 GB): about 1.3 s per batch of 32, about 100 s per epoch, about 5 GB of device memory. Colab run: [`COLAB.md`](COLAB.md).

## Results summary

Heavy synthetic defects, 241 normal test balls vs. the same balls damaged; every trained decoder scores 0.983–0.989 MSE-mean AUROC (full 40/100-epoch tables, thresholds and training curves in [`VITMAE_RESULTS.md`](VITMAE_RESULTS.md); regenerate with `uv run scripts/vitmae/grid_results.py [--field caught|flagged|threshold]`).

Takeaways:
- **Too close to call.** Every trained decoder scores 0.983–0.989 MSE-mean AUROC, and with one seed
  and 241 test balls, gaps of about 0.005 are noise. The tuned conv AE (`best.pt`, see [`AUTOENCODER.md`](AUTOENCODER.md)) gets
  0.983 / 0.978, so on these defects ViTMAE barely improves on it.
- **Pretrained decoder weights matter mainly for SSIM peak.** The random-init transformers catch only
  5–31% there, vs about 90% for the pretrained ones.
- **Thresholds don't transfer for the mean scores.** They flag far fewer than 5% of normal test balls,
  so they also miss defects.

Metric definitions, full tables (including thresholds and training curves) and the complete
observations are in [`VITMAE_RESULTS.md`](VITMAE_RESULTS.md). Regenerate the numbers from
wandb with `uv run scripts/vitmae/grid_results.py [--field caught|flagged|threshold]`.

**Caveat:** the heavy synthetic defects are easy for SSIM peak. An *untrained*, randomly initialized conv AE already gets 0.987 SSIM-peak AUROC, because flat black chunks have no local variance. Compare SSIM numbers against that floor, or against subtler defects.
