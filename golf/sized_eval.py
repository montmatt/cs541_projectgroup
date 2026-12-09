"""Evaluation helpers shared by the ViT-MAE scripts (scripts/vitmae/eval_vitmae.py, train_vitmae.py,
train_vitmae_base.py) and the PatchCore script (scripts/patchcore/patchcore.py).

These used to live in eval_vitmae.py and train_vitmae.py, but scripts shouldn't import each other, so
they moved here. The code itself is unchanged, so the numbers match earlier runs.

What's in here:
- Reconstructor turns a Meta MAE into something golf.metrics can score: it takes a batch of 128x128
  balls and gives back reconstructions of the same size. Like golf.vitmae.GolfMAE, it runs 4 passes with
  fixed masks and only uses each patch's prediction from the passes where that patch was hidden.
- Frozen is the heavy synthetic defect set (golf.dataset.Defective) with the scuff noise seeded, so every
  run gets exactly the same damage.
- SizedDefective paints the same damage at sizes 1 to 5 (SIZES), to see how small a defect each model
  can still catch.
- evaluate_sizes and score_balls score the test balls at every size. make_grid and make_size_grids draw
  the normal / reconstruction / damaged / reconstruction pictures.
- fixed_rng runs a block with seed 0 and then puts the random state back, so validation sees the same
  masks every epoch.
"""
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from golf.dataset import Defective, golf_balls
from golf.metrics import NAMES, auroc, scores

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@contextmanager
def fixed_rng(dev):
    """Run the block with seed 0, then put the random state back the way it was.

    This way every evaluation uses the same masks, while training's shuffling, masking and augmentation
    carry on as if nothing happened."""
    cpu = dev == "cpu"
    with torch.random.fork_rng(devices=[] if cpu else None, device_type="cuda" if cpu else dev):
        torch.manual_seed(0)
        yield


class Reconstructor(nn.Module):
    """Wraps a MAE so it takes [N,1,128,128] balls in [0,1] and returns reconstructions of the same shape."""

    def __init__(self, mae, eval_mask="keep", groups=4):
        super().__init__()
        self.mae, self.eval_mask = mae, eval_mask
        self.rgb, self.size = mae.in_chans == 3, mae.patch_embed.img_size[0]
        perm = torch.randperm(mae.patch_embed.num_patches, generator=torch.Generator().manual_seed(0))
        self.register_buffer("groups", torch.stack(perm.chunk(groups)), persistent=False)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def predict(self, img, order, keep):
        """Run the MAE with a fixed patch order instead of random masking. The first `keep` patches in
        `order` are the visible ones."""
        restore = order.argsort().expand(len(img), -1)

        def masking(x, _):
            mask = torch.ones(x.shape[:2], device=x.device)
            mask[:, order[:keep]] = 0
            return x[:, order[:keep]], mask, restore

        self.mae.random_masking = masking
        try:
            latent, _, ids = self.mae.forward_encoder(img, None)
        finally:
            del self.mae.random_masking  # drop our override so the model goes back to its normal random masking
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
    """Defective, but with the scuff noise seeded per ball.

    add_defect draws the scuff noise from torch's global random state, so without this the damage would
    come out slightly different every run."""

    def __init__(self, ds):
        self.ds = Defective(ds)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(i)
            return self.ds[i]


def add_sized_defect(img, mask, rng, size):
    """Copy of add_defect from golfball/dataset.py on the basic-autoencoder branch, kept exactly as it
    is so the results match plot_sizes.py there.

    `size` scales every mark; size 5 is roughly the original heavy damage. One known quirk: sc() turns
    negative crack steps into +1, so cracks only ever run down and to the right, even at size 5."""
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
    """Gives ball i the same marks (same kinds, same places) at every size; only how big they are
    changes. The scuff noise is seeded too."""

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
    """Turn a [1,H,W] or [H,W] tensor in [0,1] into an 8-bit grayscale PIL image."""
    return Image.fromarray((t.squeeze().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))


def error_map(x, r, m):
    """How far the restoration is from the input, inside the ball. Every ball uses the same scale:
    an error of 0.5 or more shows up white."""
    return ((x - r).abs() * m * 2).clamp(0, 1)


@torch.no_grad()
def restore(model, ds, idx, dev):
    """Return the chosen balls, their restorations (masked to the ball) and their ball masks, all on the CPU."""
    x, m = (torch.stack(t) for t in zip(*(ds[i] for i in idx)))
    return x, model(x.to(dev)).cpu() * m, m


def grid_balls(n, test):
    """Pick n test balls spread evenly through the test set (the same ones preview_mae.make_grid
    picks on dan-vitmae-decoders)."""
    return np.linspace(0, len(test) - 1, n).astype(int).tolist()


def make_grid(model, dev, n=8, size=None):
    """Picture with four rows: normal balls, their restorations, the same balls damaged, and those
    restorations. The damage is the heavy set by default, or the given defect size."""
    test = golf_balls("test")
    rows = []
    for ds in (test, SizedDefective(test, size) if size else Frozen(test)):
        x, r, _ = restore(model, ds, grid_balls(n, test), dev)
        rows += [torch.cat(list(t[:, 0]), 1) for t in (x, r)]
    return to_image(torch.cat(rows))


def make_size_grids(model, dev, n=8, sizes=SIZES):
    """One make_grid picture per defect size, all of the same balls, as {size: picture}."""
    return {size: make_grid(model, dev, n, size) for size in sizes}


def score_balls(model, ds, dev, size, balls, folder):
    """Same as scores(), but can also keep a record of every ball.

    If `balls` is a list, one dict per ball (with its scores) is appended to it. If `folder` is given, each
    ball's input, restoration and error map are saved there side by side. Size 0 means a normal ball."""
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
    """Check how well the model catches defects of each size.

    Yields one dict per size: defect_size, plus by_size/<score>/{auroc, caught, defect_score, normal_score}
    for each MSE/SSIM score. The last two are averages over the test balls. The threshold is the 95th
    percentile of the normal validation scores, so it's the same at every size.

    Pass `balls` and/or `folder` to also collect every test ball's scores or save its pictures (see
    score_balls)."""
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
