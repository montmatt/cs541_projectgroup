# How the upconv decoder works

The `upconv` decoder (`UpconvDecoder` in [`scripts/vitmae.py`](../scripts/vitmae.py)) replaces the
transformer decoder with a plain convolutional network. It takes the same input as the other decoders
(the frozen encoder's tokens for the 49 visible patches) and returns the same output (predictions for all
196 patches). So training, the loss and scoring are unchanged. It's row 6 in
[`VITMAE_RESULTS.md`](VITMAE_RESULTS.md). For the transformer variants, see
[`PREFIX_CAUSAL.md`](PREFIX_CAUSAL.md).

## Pipeline

| step | shape | what happens |
|---|---|---|
| encoder output | `[N, 1+49, 1024]` | `cls` + one token per visible patch |
| `decoder_embed` | `[N, 49, 512]` | drop `cls` (unused), project 1024 → 512 |
| add mask tokens | `[N, 196, 512]` | append 147 copies of one learned `mask_token` |
| unshuffle + position | `[N, 196, 512]` | put tokens back in raster order, add 2D sin-cos position embeddings |
| reshape to a grid | `[N, 512, 14, 14]` | each patch becomes one cell of a 14×14 feature map |
| 2 × `ResBlock` | `[N, 512, 14, 14]` | 3×3 conv → GroupNorm → GELU → 3×3 conv → GroupNorm, plus skip connection |
| 4 × transposed conv | `[N, 32, 224, 224]` | kernel 4, stride 2: 14 → 28 → 56 → 112 → 224; channels 512 → 256 → 128 → 64 → 32 |
| 3×3 conv | `[N, 3, 224, 224]` | to RGB (ImageNet-normalized, like the target) |
| `patchify` | `[N, 196, 768]` | back to per-patch form, so the output matches the transformer decoders |

## The key difference: local, not global

The two stages do different jobs:

1. **Filling the holes (14×14 grid).** Masked cells start as the same `mask_token` plus a position.
   The only way they get image information is the 3×3 convolutions in the residual blocks. There are
   four of them, so each cell can draw on a 9×9 block of cells around it, about ±4 patches. A
   transformer decoder lets every masked patch attend to every visible patch in the image. This
   decoder can only use visible patches nearby. With 25% of patches visible at random, a 9×9
   neighborhood almost always contains several.
2. **Painting pixels (14 → 224).** The transposed convolutions turn each cell's 512 features into a
   16×16 block of pixels, blending a little with neighboring cells along the way. This adds almost
   no extra reach across the grid.

Other differences from the transformer decoders:

- **No pretrained weights.** MAE's checkpoint has no conv decoder, so this one always starts from
  random init (`--init pretrained` is rejected).
- **No attention mask or token order.** Position on the grid is handled by the convolutions.
- **Smaller.** 12.8M trainable parameters, versus 26.1M for the depth-8 transformer.

## How it compares

It's a little behind the pretrained transformer decoders on the peak scores. On SSIM peak it's well
ahead of the randomly initialized transformers (rows 2 and 5). One possible reason: a conv's built-in
bias toward local structure makes up for not starting from pretrained weights. We haven't tested this.
See observation 5 in `VITMAE_RESULTS.md`.
