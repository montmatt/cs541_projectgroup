"""Score ViT-MAE checkpoints with the team's defect evaluation (golf.metrics + golf.sized_eval), so the
numbers line up with the conv AE and the ViT-L decoder study.

uv run scripts/vitmae/eval_vitmae.py checkpoints/vitmae.pt checkpoints/vitmae-base/best.pth
uv run scripts/vitmae/eval_vitmae.py <ckpt> --heads 3 4      # encoder/decoder heads (not stored in weights)

Reconstruction (golf.sized_eval.Reconstructor) follows golf.vitmae.GolfMAE.forward: 4 fixed complementary
masks, every patch predicted only while hidden (a visible patch would just copy the defect through),
predictions averaged.
"""
import argparse
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import golf.metrics as ev
from golf.dataset import golf_balls
from golf.metrics import evaluate, get_device
from golf.models_mae import MaskedAutoencoderViT
from golf.sized_eval import Frozen, Reconstructor, evaluate_sizes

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
    p.add_argument("--sizes", action="store_true", help="also score defect sizes 1-5")
    a = p.parse_args()
    ev.Defective = Frozen  # evaluate() looks the name up in its own module
    dev = get_device()
    for path in a.checkpoints:
        print(f"\n{path}  (eval mask {a.eval_mask})", flush=True)
        model = Reconstructor(load_model(path, a.heads), a.eval_mask).to(dev).eval()
        leak_check(model, dev)
        evaluate(model, dev)
        if a.sizes:
            list(evaluate_sizes(model, dev))  # prints as it goes
