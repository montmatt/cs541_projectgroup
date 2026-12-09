"""Score ViT-MAE checkpoints with the team's defect evaluation (evaluate.py), so the numbers line up
with the conv AE and the ViT-L decoder study.

uv run scripts/eval_vitmae.py checkpoints/vitmae.pt checkpoints/vitmae-base/best.pth
uv run scripts/eval_vitmae.py <ckpt> --heads 3 4      # encoder/decoder heads (not stored in weights)

Reconstruction follows GolfMAE.forward on dan-vitmae-decoders: 4 fixed complementary masks, every patch
predicted only while hidden (a visible patch would just copy the defect through), predictions averaged.
"""
import argparse
import random
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from golf.metrics import NAMES, auroc, evaluate, get_device, scores
from golf.dataset import Defective, golf_balls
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


def add_sized_defect(img, mask, rng, size):
    """golfball/dataset.py add_defect from basic-autoencoder, kept as-is so results match plot_sizes.py there:
    size scales every mark (5 = about the original heavy damage). Known quirk: sc() clamps negative crack
    steps to +1, so cracks only run down and to the right, even at size 5."""
    shape, scale = img.shape[1:], size / 5
    sc = lambda v: max(1, round(v * scale))
    ys, xs = mask[0].nonzero(as_tuple=True)
    pt = lambda: (xs[(k := rng.randrange(len(xs)))].item(), ys[k].item())
    for _ in range(rng.randint(3, 6)):
        canvas = Image.new("L", shape)
        d = ImageDraw.Draw(canvas)
        kind = rng.choice(["scratch", "crack", "gouge", "scuff", "chunk"])
        if kind == "scratch":
            d.line([pt(), pt()], fill=255, width=sc(rng.randint(3, 6)))
        elif kind == "crack":
            x, y = pt()
            for _ in range(rng.randint(6, 10)):
                nx, ny = x + sc(rng.randint(-14, 14)), y + sc(rng.randint(-14, 14))
                d.line([(x, y), (nx, ny)], fill=255, width=sc(rng.randint(2, 4)))
                x, y = nx, ny
        else:
            x, y = pt()
            r = sc({"gouge": rng.randint(8, 20), "scuff": rng.randint(12, 26), "chunk": rng.randint(20, 36)}[kind])
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        m = torch.from_numpy(np.asarray(canvas, dtype="float32") / 255)[None] * mask
        if kind == "scuff":
            fill = (0.5 + 0.25 * torch.randn(img.shape)).clamp(0, 1)
        else:
            fill = rng.choice([0.05, 0.95]) if kind != "chunk" else 0.0
        img = img * (1 - m) + fill * m
    return img, mask


class SizedDefective(torch.utils.data.Dataset):
    """Ball i gets the same marks (same places and kinds) at every size, only scaled; scuff noise seeded."""

    def __init__(self, ds, size):
        self.ds, self.size = ds, size

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(i)
            return add_sized_defect(*self.ds[i], random.Random(i), self.size)


SIZES = (1, 2, 3, 4, 5)


def to_image(t):
    """[1,H,W] or [H,W] in [0,1] -> 8-bit grayscale PIL image."""
    return Image.fromarray((t.squeeze().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def error_map(x, r, m):
    """|input - restoration| inside the ball, same fixed scale for every ball (0.5 or more = white)."""
    return ((x - r).abs() * m * 2).clamp(0, 1)


@torch.no_grad()
def restore(model, ds, idx, dev):
    """Inputs, scoring restorations (masked to the ball) and ball masks of the chosen items, on the CPU."""
    x, m = (torch.stack(t) for t in zip(*(ds[i] for i in idx)))
    return x, model(x.to(dev)).cpu() * m, m


def grid_balls(n, test):
    """Same choice of test balls as preview_mae.make_grid on dan-vitmae-decoders."""
    return np.linspace(0, len(test) - 1, n).astype(int).tolist()


def make_grid(model, dev, n=8, size=None):
    """Rows: normal / restoration / damaged / restoration, as in preview_mae.make_grid. Damage: the
    original heavy kind, or the given defect size."""
    test = golf_balls("test")
    rows = []
    for ds in (test, SizedDefective(test, size) if size else Frozen(test)):
        x, r, _ = restore(model, ds, grid_balls(n, test), dev)
        rows += [torch.cat(list(t[:, 0]), 1) for t in (x, r)]
    return to_image(torch.cat(rows))


def make_size_grids(model, dev, n=8, sizes=SIZES):
    """{size: make_grid picture}, one per defect size, all of the same balls."""
    return {size: make_grid(model, dev, n, size) for size in sizes}


def score_balls(model, ds, dev, size, balls, folder):
    """scores(), also appending one dict per ball to `balls` (if given) and, with a folder, saving each
    ball's input | restoration | error strip there. size 0 = normal ball."""
    outs = []
    hook = model.register_forward_hook(lambda mod, args, y: outs.append(y.cpu())) if folder else None
    try:
        s = scores(model, ds, dev)
    finally:
        if hook:
            hook.remove()
    if balls is None:
        return s
    outs = torch.cat(outs) if folder else None
    for i in range(len(ds)):
        row = {"ball": i, "size": size, **{name: s[k][i].item() for k, name in enumerate(NAMES)}}
        if folder:
            x, m = ds[i]
            r = outs[i] * m
            row["image"] = f"ball{i:03d}_size{size}.png"
            to_image(torch.cat([x, r, error_map(x, r, m)], 2)).save(folder / row["image"])
        balls.append(row)
    return s


def evaluate_sizes(model, dev, sizes=SIZES, balls=None, folder=None):
    """Detection vs defect size. Yields one flat dict per size: defect_size, and for each MSE/SSIM score
    by_size/<score>/{auroc, caught, defect_score, normal_score} (the last two: average over the test balls).
    The threshold (95th percentile of normal val scores) doesn't depend on the size.
    balls/folder: also collect every test ball's scores / save its images, see score_balls."""
    val, test = golf_balls("val"), golf_balls("test")
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    sv, s0 = scores(model, val, dev), score_balls(model, test, dev, 0, balls, folder)
    for size in sizes:
        s1 = score_balls(model, SizedDefective(test, size), dev, size, balls, folder)
        row = {"defect_size": size}
        for i, name in enumerate(NAMES):
            thr = sv[i].quantile(0.95).item()
            r = {"auroc": auroc(s0[i], s1[i]), "caught": (s1[i] > thr).float().mean().item(),
                 "defect_score": s1[i].mean().item(), "normal_score": s0[i].mean().item()}
            row.update({f"by_size/{name}/{k}": v for k, v in r.items()})
        print(f"size {size}: " + "  |  ".join(
            f"{name} AUROC {row[f'by_size/{name}/auroc']:.3f} caught {row[f'by_size/{name}/caught']:.2f}"
            for name in NAMES), flush=True)
        yield row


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
    import golf.metrics as ev
    ev.Defective = Frozen  # evaluate() looks the name up in its own module
    dev = get_device()
    for path in a.checkpoints:
        print(f"\n{path}  (eval mask {a.eval_mask})", flush=True)
        model = Reconstructor(load_model(path, a.heads), a.eval_mask).to(dev).eval()
        leak_check(model, dev)
        evaluate(model, dev)
        if a.sizes:
            list(evaluate_sizes(model, dev))  # prints as it goes
