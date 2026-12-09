"""Pretrained ViTMAE-Large encoder (frozen) + swappable decoders for golf-ball anomaly detection.

Ported from Meta's MAE (https://github.com/facebookresearch/mae, models_mae.py / util/pos_embed.py,
CC-BY-NC 4.0) without the timm dependency: `Block` reimplements timm's ViT block with the same
parameter names so the official checkpoint loads with strict=True, and takes an attention mask
(for the prefix-causal decoder).

Weights: mae_visualize_vit_large.pth, the only official checkpoint that ships the decoder too
(trained on ImageNet-normalized pixels, norm_pix_loss=False). Downloaded to checkpoints/ on first
use and memory-mapped, so only the tensors a model needs are read. Nothing loads at import time.

Decoders (all map encoder latent [N,1+K,1024] + ids_shuffle [N,196] -> patch preds [N,196,16*16*3]):
  vit    - the original bidirectional transformer decoder (any depth <= 8 when pretrained)
  causal - same blocks, prefix-causal attention: visible tokens attend to each other; masked tokens
           (raster order) attend to all visible tokens and earlier masked ones
  upconv - tokens on the 14x14 grid -> residual convs -> 4 transposed convs to 224x224

Works on cuda (bf16 autocast), mps and cpu (fp32).
uv run -m golf.vitmae   # self-check on the default device (downloads the checkpoint if missing)
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from golf.common import ROOT

CKPT_URL = "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large.pth"
CKPT = ROOT / "checkpoints" / "mae_visualize_vit_large.pth"
IMG, P = 224, 16
GRID = IMG // P            # 14
L = GRID * GRID            # 196 patches
ENC_DIM, ENC_DEPTH, ENC_HEADS = 1024, 24, 16
DEC_DIM, DEC_DEPTH, DEC_HEADS = 512, 8, 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet, as in MAE pretraining
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- building blocks (from MAE/timm)

def get_2d_sincos_pos_embed(dim, grid, cls_token=False):
    """Fixed 2D sin-cos position embedding [1, grid*grid (+1), dim] (MAE util/pos_embed.py)."""
    def emb_1d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    g = np.meshgrid(np.arange(grid, dtype=np.float32), np.arange(grid, dtype=np.float32))  # w first
    emb = np.concatenate([emb_1d(dim // 2, g[0]), emb_1d(dim // 2, g[1])], axis=1)
    if cls_token:
        emb = np.concatenate([np.zeros([1, dim]), emb], axis=0)
    return torch.from_numpy(emb).float().unsqueeze(0)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # mask: bool, True = may attend
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm ViT block; parameter names match timm so MAE checkpoints load as-is."""
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim, eps=1e-6), Attention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim, eps=1e-6), Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        return x + self.mlp(self.norm2(x))


def init_weights(m):
    """MAE's init: xavier-uniform Linear, unit LayerNorm."""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def patchify(imgs):
    """[N,C,224,224] -> [N,196,16*16*C], (p, q, c) order as in MAE."""
    N, C = imgs.shape[:2]
    x = imgs.reshape(N, C, GRID, P, GRID, P)
    return torch.einsum("nchpwq->nhwpqc", x).reshape(N, L, P * P * C)


def unpatchify(x, C=3):
    N = x.shape[0]
    x = x.reshape(N, GRID, GRID, P, P, C)
    return torch.einsum("nhwpqc->nchpwq", x).reshape(N, C, IMG, IMG)


# ---------------------------------------------------------------- encoder

class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, ENC_DIM, P, P)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class MAEEncoder(nn.Module):
    """ViT-L/16 MAE encoder. Runs only on the kept patches (ids_keep), like forward_encoder."""
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, ENC_DIM))
        self.pos_embed = nn.Parameter(get_2d_sincos_pos_embed(ENC_DIM, GRID, True), requires_grad=False)
        self.blocks = nn.ModuleList(Block(ENC_DIM, ENC_HEADS) for _ in range(ENC_DEPTH))
        self.norm = nn.LayerNorm(ENC_DIM, eps=1e-6)

    def forward(self, x, ids_keep):
        x = self.patch_embed(x) + self.pos_embed[:, 1:]
        x = torch.gather(x, 1, ids_keep[..., None].expand(-1, -1, x.shape[-1]))
        x = torch.cat([(self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1), x], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# ---------------------------------------------------------------- decoders

def prefix_causal_mask(keep, device=None):
    """[1+L,1+L] bool, True = may attend. Sequence is [cls, K visible, L-K masked (raster order)]:
    every token sees the prefix (cls + visible); masked tokens also see earlier masked tokens."""
    i = torch.arange(1 + L, device=device)
    return (i[None, :] < 1 + keep) | (i[None, :] <= i[:, None])


class TransformerDecoder(nn.Module):
    """MAE decoder (models_mae.py forward_decoder); attribute names match the checkpoint."""
    def __init__(self, depth=DEC_DEPTH, causal=False):
        super().__init__()
        self.causal = causal
        self.decoder_embed = nn.Linear(ENC_DIM, DEC_DIM)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DEC_DIM))
        self.decoder_pos_embed = nn.Parameter(get_2d_sincos_pos_embed(DEC_DIM, GRID, True), requires_grad=False)
        self.decoder_blocks = nn.ModuleList(Block(DEC_DIM, DEC_HEADS) for _ in range(depth))
        self.decoder_norm = nn.LayerNorm(DEC_DIM, eps=1e-6)
        self.decoder_pred = nn.Linear(DEC_DIM, P * P * 3)
        self.apply(init_weights)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, latent, ids_shuffle):
        N, keep = len(latent), latent.shape[1] - 1
        x = self.decoder_embed(latent)
        pos = self.decoder_pos_embed[:, 1:].expand(N, -1, -1)
        tok = torch.cat([x[:, 1:], self.mask_token.expand(N, L - keep, -1)], 1)
        if self.causal:
            # visible tokens keep their encoder order; masked ones go after them in raster order
            order = torch.cat([ids_shuffle[:, :keep], ids_shuffle[:, keep:].sort(1).values], 1)
            tok = tok + torch.gather(pos, 1, order[..., None].expand(-1, -1, DEC_DIM))
            mask = prefix_causal_mask(keep, x.device)
        else:  # original: unshuffle to raster order, full attention
            tok = torch.gather(tok, 1, ids_shuffle.argsort(1)[..., None].expand(-1, -1, DEC_DIM)) + pos
            mask = None
        x = torch.cat([x[:, :1] + self.decoder_pos_embed[:, :1], tok], 1)
        for blk in self.decoder_blocks:
            x = blk(x, mask)
        x = self.decoder_pred(self.decoder_norm(x))[:, 1:]
        if self.causal:  # back to raster order
            x = torch.empty_like(x).scatter_(1, order[..., None].expand(-1, -1, x.shape[-1]), x)
        return x


def conv_block(cin, cout, up=False):
    conv = nn.ConvTranspose2d(cin, cout, 4, 2, 1) if up else nn.Conv2d(cin, cout, 3, 1, 1)
    return nn.Sequential(conv, nn.GroupNorm(32, cout), nn.GELU())


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv_block(c, c), nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(32, c))

    def forward(self, x):
        return F.gelu(x + self.body(x))


class UpconvDecoder(nn.Module):
    """Tokens (visible + mask tokens, with pos embed) on the 14x14 grid -> 2 residual 3x3 conv blocks
    (spread context into the masked cells) -> 4 stride-2 transposed convs (14->224) -> 3x3 conv to RGB."""
    def __init__(self, width=DEC_DIM, res_blocks=2):
        super().__init__()
        self.decoder_embed = nn.Linear(ENC_DIM, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        self.decoder_pos_embed = nn.Parameter(get_2d_sincos_pos_embed(width, GRID), requires_grad=False)
        c = [width, width // 2, width // 4, width // 8, width // 16]  # 512 256 128 64 32
        self.body = nn.Sequential(
            *[ResBlock(width) for _ in range(res_blocks)],
            *[conv_block(c[i], c[i + 1], up=True) for i in range(4)],
            nn.Conv2d(c[4], 3, 3, 1, 1))
        self.apply(init_weights)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, latent, ids_shuffle):
        N, keep = len(latent), latent.shape[1] - 1
        x = self.decoder_embed(latent[:, 1:])  # cls token unused
        tok = torch.cat([x, self.mask_token.expand(N, L - keep, -1)], 1)
        tok = torch.gather(tok, 1, ids_shuffle.argsort(1)[..., None].expand(-1, -1, x.shape[-1]))
        grid = (tok + self.decoder_pos_embed).transpose(1, 2).reshape(N, -1, GRID, GRID)
        return patchify(self.body(grid))


# ---------------------------------------------------------------- full model

class GolfMAE(nn.Module):
    """Frozen pretrained encoder + trainable decoder, on our 1x128x128 [0,1] ball crops.

    train_loss(x, m): random masking, MSE in normalized pixel space over masked patches ∩ ball pixels.
    forward(x): full reconstruction [N,1,128,128] in [0,1] from fixed complementary masks, so every
    patch is predicted from context (never mask_ratio=0, which would copy defects through).
      eval_mask="keep": 4 passes, each keeps one quarter visible (75% masked, as in training);
                        each patch's 3 predictions are averaged.
      eval_mask="hide": 4 passes, each hides one quarter (25% masked); one prediction per patch.
    """
    def __init__(self, encoder, decoder, mask_ratio=0.75, eval_mask="keep", groups=4):
        super().__init__()
        self.encoder, self.decoder = encoder.requires_grad_(False), decoder
        self.mask_ratio, self.eval_mask = mask_ratio, eval_mask
        perm = torch.randperm(L, generator=torch.Generator().manual_seed(0))
        self.register_buffer("groups", torch.stack(perm.chunk(groups)), persistent=False)
        self.register_buffer("mean", MEAN, persistent=False)
        self.register_buffer("std", STD, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def preprocess(self, x):
        x = F.interpolate(x, IMG, mode="bilinear", align_corners=False).clamp(0, 1)
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std

    def predict(self, img, ids_shuffle, keep):
        """Patch predictions [N,196,768] given a per-sample patch order (first `keep` visible)."""
        with torch.autocast("cuda", torch.bfloat16, enabled=img.device.type == "cuda"):
            with torch.no_grad():
                latent = self.encoder(img, ids_shuffle[:, :keep])
            return self.decoder(latent, ids_shuffle).float()

    def train_loss(self, x, m, generator=None):
        N, keep = len(x), int(L * (1 - self.mask_ratio))
        img = self.preprocess(x)
        ids_shuffle = torch.rand(N, L, generator=generator).argsort(1).to(x.device)  # CPU RNG
        pred = self.predict(img, ids_shuffle, keep)
        err = ((pred - patchify(img)) ** 2).view(N, L, P * P, 3).mean(-1)   # per pixel [N,L,256]
        masked = torch.zeros(N, L, device=x.device).scatter_(1, ids_shuffle[:, keep:], 1.0)
        w = patchify(F.interpolate(m, IMG, mode="nearest")) * masked[..., None]
        return (err * w).sum() / w.sum().clamp(min=1)

    def forward(self, x):
        N = len(x)
        img = self.preprocess(x)
        total = torch.zeros(N, L, P * P * 3, device=x.device)
        count = torch.zeros(1, L, 1, device=x.device)
        for g in range(len(self.groups)):
            rest = torch.cat([self.groups[j] for j in range(len(self.groups)) if j != g])
            order = torch.cat([self.groups[g], rest] if self.eval_mask == "keep" else [rest, self.groups[g]])
            keep = len(self.groups[g]) if self.eval_mask == "keep" else len(rest)
            pred = self.predict(img, order.expand(N, -1), keep)
            hidden = torch.zeros(1, L, 1, device=x.device)
            hidden[0, order[keep:]] = 1
            total, count = total + pred * hidden, count + hidden
        rgb = unpatchify(total / count) * self.std + self.mean
        out = F.interpolate(rgb.mean(1, keepdim=True), x.shape[-1], mode="bilinear", antialias=True)
        return out.clamp(0, 1)


# ---------------------------------------------------------------- loading / saving

def pretrained_state():
    """Official checkpoint state dict, memory-mapped (tensors are read only when used).
    Downloads it to checkpoints/ if missing."""
    if not CKPT.exists():
        CKPT.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(CKPT_URL, str(CKPT))
    return torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)["model"]


def make_decoder(decoder="vit", depth=DEC_DEPTH):
    if decoder == "upconv":
        return UpconvDecoder()
    return TransformerDecoder(depth, causal=decoder == "causal")


def build(decoder="vit", depth=DEC_DEPTH, init="pretrained", mask_ratio=0.75, eval_mask="keep"):
    """Pretrained frozen encoder + one decoder. init="pretrained" (vit/causal only) loads the
    original decoder's weights (first `depth` blocks if depth < 8); "random" uses MAE's init."""
    sd = pretrained_state()
    is_dec = lambda k: k.startswith("decoder_") or k == "mask_token"
    enc = MAEEncoder()
    enc.load_state_dict({k: v for k, v in sd.items() if not is_dec(k)})  # strict
    dec = make_decoder(decoder, depth)
    if init == "pretrained":
        assert decoder != "upconv", "upconv has no pretrained weights"
        assert depth <= DEC_DEPTH
        use = lambda k: is_dec(k) and (not k.startswith("decoder_blocks.") or int(k.split(".")[1]) < depth)
        dec.load_state_dict({k: v for k, v in sd.items() if use(k)})  # strict
    return GolfMAE(enc, dec, mask_ratio, eval_mask)


def save_decoder(model, path, **config):
    """Decoder weights only (~0.1 GB, not the 1.2 GB encoder) + the config needed to rebuild it."""
    torch.save({"config": config, "state": model.decoder.state_dict()}, path)


def load_trained(path, eval_mask=None):
    """Rebuild a GolfMAE from save_decoder output: pretrained encoder + the saved decoder
    (the original pretrained decoder is not loaded)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["config"]
    model = build(c["decoder"], c["depth"], "random", c["mask_ratio"], eval_mask or c["eval_mask"])
    model.decoder.load_state_dict(ck["state"])
    return model


if __name__ == "__main__":
    from golf.metrics import get_device
    from golf.dataset import golf_balls

    torch.manual_seed(0)
    dev = get_device()
    N, keep = 2, 49
    model = build("vit")  # the only checkpoint load; the checks below reuse its modules
    print(f"device {dev}; checkpoint loads strictly (encoder + decoder)")

    # 1. depth slicing: first d pretrained blocks load strictly (reuses the loaded decoder's weights)
    sd = model.decoder.state_dict()
    for d in (1, 4):
        TransformerDecoder(d).load_state_dict(
            {k: v for k, v in sd.items() if not k.startswith("decoder_blocks.") or int(k.split(".")[1]) < d})
    print("depth slicing ok")

    # 2. bidirectional decoder == reference forward_decoder (ids_restore unshuffle) from models_mae.py
    dec = model.decoder
    latent = torch.randn(N, 1 + keep, ENC_DIM)
    ids_shuffle = torch.rand(N, L).argsort(1)
    with torch.no_grad():
        x = dec.decoder_embed(latent)
        ids_restore = ids_shuffle.argsort(1)
        x_ = torch.cat([x[:, 1:], dec.mask_token.repeat(N, L + 1 - x.shape[1], 1)], 1)
        x_ = torch.gather(x_, 1, ids_restore[..., None].repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1], x_], 1) + dec.decoder_pos_embed
        for blk in dec.decoder_blocks:
            x = blk(x)
        ref = dec.decoder_pred(dec.decoder_norm(x))[:, 1:]
        assert torch.allclose(dec(latent, ids_shuffle), ref, atol=1e-5)
    print("bidirectional decoder matches reference")

    # 3. prefix-causal mask: structure, and outputs can't depend on later tokens
    m = prefix_causal_mask(3)[:7, :7]
    assert m[:, :4].all() and not m[:4, 4:].any() and torch.equal(m[4:, 4:], torch.ones(3, 3).tril().bool())
    blk, mask = Block(DEC_DIM, DEC_HEADS).eval(), prefix_causal_mask(keep)
    t = torch.randn(1, 1 + L, DEC_DIM)
    t2 = t.clone()
    t2[:, -1] += 1
    with torch.no_grad():
        assert torch.allclose(blk(t, mask)[:, :-1], blk(t2, mask)[:, :-1], atol=1e-5)
        assert TransformerDecoder(2, causal=True)(latent, ids_shuffle).shape == (N, L, P * P * 3)
        assert UpconvDecoder()(latent, ids_shuffle).shape == (N, L, P * P * 3)
    print("prefix-causal mask ok; causal + upconv shapes ok")

    # 4. on-device: zero-shot reconstruction, then one training step per decoder type (exercises
    #    every op incl. backward on mps/cuda) with time and memory per batch of 32
    ds = golf_balls("val")
    x, msk = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in range(32))))
    model.to(dev).eval()
    with torch.no_grad():
        r = model(x)
    mse = (((r - x) ** 2) * msk).sum() / msk.sum()
    assert r.shape == x.shape and 0 <= r.min() and r.max() <= 1
    print(f"zero-shot recon pixel MSE (ball) {mse:.5f}")
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(dev, lambda: None)
    for name in ("vit", "causal", "upconv"):
        model.decoder = make_decoder(name).to(dev)
        model.train()
        opt = torch.optim.AdamW(model.decoder.parameters(), 1e-4)
        for step in range(3):  # first step includes warm-up/compilation
            t0 = time.time()
            loss = model.train_loss(x, msk)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sync()
        mem = torch.mps.driver_allocated_memory() if dev == "mps" else \
            torch.cuda.max_memory_allocated() if dev == "cuda" else 0
        print(f"{name:7s} train step ok: loss {loss.item():.3f}, {time.time() - t0:.2f}s/batch of 32, "
              f"device memory {mem / 2**30:.1f} GB")
