# How the prefix-causal decoder works

The `causal` decoder in [`scripts/vitmae.py`](../scripts/vitmae.py) uses the same transformer blocks as
the original MAE decoder (`vit`). Only two things differ: the order of the tokens, and an attention
mask that limits which tokens each token can look at. This page explains both, using a small example.
For results, see rows 0c, 4 and 5 in [`VITMAE_RESULTS.md`](VITMAE_RESULTS.md).

## Starting point: the bidirectional MAE decoder

The image is split into a 14×14 grid of 16×16 patches (196 patches). The encoder sees only the 49
**visible** patches (25%) and outputs one token for each, plus a `cls` token. The decoder then builds a
sequence of 197 tokens:

- `cls` plus the 49 encoded visible tokens;
- 147 copies of one learned `mask_token`, one for each **masked** patch. These carry no image content.
  The only thing that tells them apart is their position embedding.

The original decoder puts the 196 patch tokens back in raster order (row by row) and uses **full
attention**: every token can attend to every other token. Each masked token's prediction is built
from the visible tokens and from the other masked tokens' intermediate states.

## What prefix-causal changes

### 1. Token order

The sequence is rearranged in `TransformerDecoder.forward`:

```
[ cls | visible tokens (in encoder order) | masked tokens (in raster order) ]
  ←────────── prefix: 1 + keep ──────────→ ←──────── L − keep ────────→
```

Because the sequence is no longer in raster order, each token gets the position embedding of **its own
grid cell** (`gather(pos, 1, order)`). So the model still knows where every patch sits in the image.
After the last block, the predictions are scattered back to raster order (`scatter_(1, order, x)`).
Everything downstream (loss, `GolfMAE.forward`, scoring) never sees the reordering.

### 2. Attention mask

```python
def prefix_causal_mask(keep, device=None):
    i = torch.arange(1 + L, device=device)
    return (i[None, :] < 1 + keep) | (i[None, :] <= i[:, None])
```

This is a `[197, 197]` boolean matrix. Rows are queries (the token doing the looking), columns are keys
(the token being looked at), and `True` means "may attend". It's passed straight to
`F.scaled_dot_product_attention(attn_mask=mask)`. A query `i` may attend to key `j` if either:

- `j < 1 + keep`: the key is in the **prefix** (`cls` or a visible token). Everyone can see the
  prefix; or
- `j <= i`: the key comes **at or before** the query in the sequence. This is the usual causal rule.

Together this gives:

| query | can attend to |
|---|---|
| `cls` / visible token | the whole prefix, and **no** masked tokens |
| masked token | the whole prefix, earlier masked tokens (in raster order) and itself |

## Small example

Take a toy image with 6 patches in a 2×3 grid, of which 2 are visible:

```
patch grid      visible: 4, 1  (order the encoder got them in)
 0 1 2          masked:  0, 2, 3, 5  (sorted into raster order)
 3 4 5
```

Sequence: `[cls, p4, p1, p0, p2, p3, p5]`, prefix length `1 + keep = 3`. The mask
(✓ = may attend, · = blocked):

| query ↓ / key → | cls | p4 | p1 | p0 | p2 | p3 | p5 |
|---|---|---|---|---|---|---|---|
| **cls** | ✓ | ✓ | ✓ | · | · | · | · |
| **p4** (visible) | ✓ | ✓ | ✓ | · | · | · | · |
| **p1** (visible) | ✓ | ✓ | ✓ | · | · | · | · |
| **p0** (masked) | ✓ | ✓ | ✓ | ✓ | · | · | · |
| **p2** (masked) | ✓ | ✓ | ✓ | ✓ | ✓ | · | · |
| **p3** (masked) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | · |
| **p5** (masked) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Read it as a full block over the prefix (top-left 3×3 plus the first 3 columns of every row), and a
lower-triangular block over the masked tokens. The real model has the same shape at 197×197, with a
50-token prefix and 147 masked tokens.

The bidirectional decoder would have a ✓ in every cell.

## What it does and doesn't mean

- **Visible tokens are never affected by masked tokens.** In the bidirectional decoder, visible
  tokens also attend to the mask tokens. Here the prefix is computed only from itself, so it stays a
  pure summary of the real image content.
- **It isn't autoregressive generation.** In a language model, causal attention lets token *t* read the
  *actual* earlier tokens. Here, an earlier masked token is only a `mask_token` plus its position, so it
  contains no pixels, and the true or predicted pixels of earlier patches are never fed back in. All the
  image information still comes from the visible patches. The mask only changes **how** masked
  positions share computation: patch 5 can use patch 0's intermediate state, but not the other way
  round.
- **It's one forward pass.** All 147 masked patches are predicted at once, the same as the original
  decoder, so training and evaluation cost the same.
- **Raster order is a choice.** Masked tokens are sorted by grid index (row by row), so a masked patch
  can attend to the masked patches above it and to its left, but not below or right.

## Why the zero-shot causal row is worse

Row 0c loads the pretrained bidirectional decoder weights and runs them under this mask without
training. Those weights were learned with full attention, so blocking most of the attention matrix
gives inputs they never saw during pretraining. That's why its scores are worse than the bidirectional
zero-shot row (row 0). After finetuning (row 4) the decoder adapts, and it ends up tied with the
bidirectional decoder (observation 5 in `VITMAE_RESULTS.md`).
