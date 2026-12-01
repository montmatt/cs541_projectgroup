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

built by:

```python
order = torch.cat([ids_shuffle[:, :keep], ids_shuffle[:, keep:].sort(1).values], 1)
```

- **Visible tokens are not sorted.** They keep the order the encoder received them in. In training
  `ids_shuffle` is a random permutation, so that order is random. In evaluation it's the order of the
  fixed `groups` chunk (a seeded `randperm`), also unsorted. This has no effect: the prefix tokens all
  attend to each other fully, and each carries its own grid position embedding.
- **Masked tokens are sorted** into raster order (`.sort(1)`). This is the only part where order
  matters, because under the causal rule each masked token sees only the ones before it.

Compare the bidirectional `vit` decoder: `[cls | all 196 patches in raster order]`, unshuffled with
`ids_shuffle.argsort(1)`, so visible and mask tokens are mixed as they sit in the image. With full
attention and position embeddings, order has no effect there either. Raster order just matches Meta's
`forward_decoder`.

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

### Layer by layer

"Earlier" applies only among masked tokens. Every masked token sees the whole prefix, wherever those
visible patches sit in the image.

- **Block 1 input:** all masked tokens are blank (`mask_token` plus position).
- **After block 1:** p0 has gathered information from `cls`, p4 and p1. p5 attended to p0, p2 and
  p3 too, but they were still blank, so they added little beyond their positions.
- **After block 2:** p0 now holds a block-1 state, so when p5 attends to it, it reads processed
  visible-patch information. Each block carries this one step further forward.
- **Never backward:** the mask is the same in every block, so p0 never receives anything from p2, p3
  or p5, and the prefix never receives anything from a masked token.

Every state still traces back to the visible patches. Earlier masked tokens pass along processed
versions of that information, never new pixels.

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

## So how is it different from the original decoder?

In terms of **information**, it isn't. Both decoders build every prediction from the same 49 visible
patches, because the mask tokens carry no pixels in either one. What differs is **which attention
connections are allowed** while the decoder computes:

- **Mask tokens don't stay empty.** A mask token is blank only at the input to the first block. After
  one block it has gathered information from the visible tokens and become an intermediate state. In
  the bidirectional decoder, visible tokens read those states in later blocks. The prefix-causal
  decoder cuts that path.
- **Sharing among masked patches is one-way.** Bidirectional: every masked patch reads every other
  masked patch's state. Prefix-causal: only earlier ones, in raster order. This is lopsided. The first
  masked patch (top-left) gets only the prefix and itself, while the last (bottom-right) can draw on
  all 146 others.
- **It's a restriction, not a new ability.** Blocking those connections is something the
  bidirectional decoder could learn on its own (approximately, since softmax never gives exact zeros).
  So the prefix-causal decoder can't compute anything the bidirectional one couldn't. It's a constraint,
  and whether that constraint helps is an empirical question.

The results fit this picture. Row 4 (prefix-causal) and row 1 (bidirectional) are tied on MSE and
nearly tied on SSIM peak. A fair way to describe the prefix-causal decoder is as an **ablation of the
attention pattern**, not a different reconstruction method, and on this data the attention pattern
doesn't matter.

Telling the two apart would need real content in the causal part, as in AIM (below). For example,
earlier predicted patches could be fed back in autoregressively. That's a different and more expensive
decoder, and it's not implemented.

## Why the zero-shot causal row is worse

Row 0c loads the pretrained bidirectional decoder weights and runs them under this mask without
training. Those weights were learned with full attention, so blocking most of the attention matrix
gives inputs they never saw during pretraining. That's why its scores are worse than the bidirectional
zero-shot row (row 0). After finetuning (row 4) the decoder adapts, and it ends up tied with the
bidirectional decoder (observation 5 in `VITMAE_RESULTS.md`).

## Where the idea comes from

The mask is the **prefix LM** pattern from language modeling: full attention over the input
(the prefix) and causal attention over the rest. AIM brought it to image patches:

> Alaaeldin El-Nouby et al. *Scalable Pre-training of Large Autoregressive Image Models.* ICML 2024
> (PMLR 235). [arXiv:2401.08541](https://arxiv.org/abs/2401.08541)

AIM pretrains a vision transformer to predict image patches autoregressively. Instead of fully causal
attention, it uses prefix attention borrowed from T5 (Raffel et al., JMLR 2020): the prefix patches
attend to each other bidirectionally and aren't predicted, and the patches after them are causal.

**How ours differs:**

- **What the causal tokens contain.** In AIM, each token after the prefix is a *real* image patch, so
  a later prediction reads the actual pixels of earlier patches. Ours are empty `mask_token`s (a
  learned vector plus a position), so the causal part passes no pixel information forward. Only the
  visible prefix carries image content.
- **What it's for.** AIM trains an *encoder* with an autoregressive objective. We keep MAE's frozen
  encoder and masked-patch objective, and use the mask only inside the decoder, to restrict how masked
  positions share computation.
- **Output.** AIM predicts the next patch from the ones before it. We predict all 147 masked patches at
  once from 49 random visible ones, in one forward pass.
