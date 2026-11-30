"""Score ViT-MAE checkpoints with the team's defect evaluation (evaluate.py), so the numbers line up
with the conv AE and the ViT-L decoder study.

uv run scripts/eval_vitmae.py checkpoints/vitmae.pt checkpoints/vitmae-base/best.pth
uv run scripts/eval_vitmae.py <ckpt> --heads 3 4      # encoder/decoder heads (not stored in weights)

Reconstruction follows GolfMAE.forward on dan-vitmae-decoders: 4 fixed complementary masks, every patch
predicted only while hidden (a visible patch would just copy the defect through), predictions averaged.
"""
import argparse
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluate import evaluate, get_device
from golf_dataset import Defective, golf_balls
from models_mae import MaskedAutoencoderViT

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# embed_dim -> (encoder, decoder) heads: ViT-B (Meta), train_vitmae.build_model, checkpoints-v1 (its
# config was never committed; 3/4 is the combination with by far the lowest masked val loss)
HEADS = {768: (12, 16), 512: (8, 4), 192: (3, 4)}


def load_model(path, heads=None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("args", {}).get("norm_pix_loss"):
        raise SystemExit(f"{path}: trained with --norm-pix-loss, whose predictions aren't pixels; can't score it")
    sd = ck.get("model", ck)
    if "decoder_pred.weight" not in sd:
        raise SystemExit(f"{path}: no decoder (classification checkpoint?); can't reconstruct")
    dim, chans, p, _ = sd["patch_embed.proj.weight"].shape
    depth = lambda prefix: len({k.split(".")[1] for k in sd if k.startswith(prefix)})
    heads = heads or HEADS.get(dim)
    if heads is None:
        raise SystemExit(f"{path}: unknown embed dim {dim}, pass --heads ENC DEC")
    # Meta's factory uses eps 1e-6; train_vitmae.py uses the LayerNorm default
    norm = partial(nn.LayerNorm, eps=1e-6) if chans == 3 else nn.LayerNorm
    model = MaskedAutoencoderViT(
        img_size=int((sd["pos_embed"].shape[1] - 1) ** .5) * p, patch_size=p, in_chans=chans, embed_dim=dim,
        depth=depth("blocks."), num_heads=heads[0], decoder_embed_dim=sd["decoder_embed.weight"].shape[0],
        decoder_depth=depth("decoder_blocks."), decoder_num_heads=heads[1], norm_layer=norm)
    model.load_state_dict(sd, strict=True)
    return model


class Reconstructor(nn.Module):
    """[N,1,128,128] in [0,1] -> reconstruction of the same shape."""

    def __init__(self, mae, eval_mask="keep", groups=4):
        super().__init__()
        self.mae, self.eval_mask = mae, eval_mask
        self.rgb, self.size = mae.in_chans == 3, mae.patch_embed.img_size[0]
        perm = torch.randperm(mae.patch_embed.num_patches, generator=torch.Generator().manual_seed(0))
        self.register_buffer("groups", torch.stack(perm.chunk(groups)), persistent=False)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def predict(self, img, order, keep):
        """MAE forward with a fixed patch order (first `keep` visible) instead of random masking."""
        restore = order.argsort().expand(len(img), -1)

        def masking(x, _):
            mask = torch.ones(x.shape[:2], device=x.device)
            mask[:, order[:keep]] = 0
            return x[:, order[:keep]], mask, restore

        self.mae.random_masking = masking
        try:
            latent, _, ids = self.mae.forward_encoder(img, None)
        finally:
            del self.mae.random_masking  # back to the class's random masking
        return self.mae.forward_decoder(latent, ids)

    def forward(self, x):
        img = x
        if self.rgb:
            img = F.interpolate(x, self.size, mode="bicubic", align_corners=False).clamp(0, 1)
            img = (img.expand(-1, 3, -1, -1) - self.mean) / self.std
        total = count = 0
        for g in range(len(self.groups)):
            one = self.groups[g]
            rest = torch.cat([self.groups[j] for j in range(len(self.groups)) if j != g])
            order, keep = (torch.cat([one, rest]), len(one)) if self.eval_mask == "keep" else (
                torch.cat([rest, one]), len(rest))
            hidden = torch.zeros(1, len(order), 1, device=x.device)
            hidden[0, order[keep:]] = 1
            total, count = total + self.predict(img, order, keep) * hidden, count + hidden
        out = self.mae.unpatchify(total / count)
        if self.rgb:
            out = (out * self.std + self.mean).mean(1, keepdim=True)
            out = F.interpolate(out, x.shape[-1], mode="bilinear", antialias=True)
        return out.clamp(0, 1)


class Frozen(torch.utils.data.Dataset):
    """Defective with its scuff noise seeded per item: add_defect's torch.randn uses the global RNG."""

    def __init__(self, ds):
        self.ds = Defective(ds)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(i)
            return self.ds[i]


@torch.no_grad()
def leak_check(model, dev):
    """A hidden patch must not influence its own prediction: change it, the prediction must not move."""
    x, _ = next(iter(DataLoader(golf_balls("test"), 2)))
    m, order = model.mae, torch.cat(list(model.groups))
    keep = len(model.groups[0])
    size = (2, m.in_chans, model.size, model.size)
    img = F.interpolate(x.to(dev), model.size).expand(size).clone()
    a = model.predict(img, order, keep)
    patches = m.patchify(img)
    patches[:, order[keep:]] = 0.5
    b = model.predict(m.unpatchify(patches), order, keep)
    assert torch.allclose(a, b, atol=1e-3), "masked pixels leak into the reconstruction"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--heads", type=int, nargs=2, metavar=("ENC", "DEC"), help="override the head counts")
    p.add_argument("--eval-mask", choices=["keep", "hide"], default="keep",
                   help="keep: 1/4 visible per pass, as in training; hide: 1/4 hidden")
    a = p.parse_args()
    import evaluate as ev
    ev.Defective = Frozen  # evaluate() looks the name up in its own module
    dev = get_device()
    for path in a.checkpoints:
        print(f"\n{path}  (eval mask {a.eval_mask})", flush=True)
        model = Reconstructor(load_model(path, a.heads), a.eval_mask).to(dev).eval()
        leak_check(model, dev)
        evaluate(model, dev)
