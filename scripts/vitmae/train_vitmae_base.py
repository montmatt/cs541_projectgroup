"""ViT-MAE base: keep Meta's pretrained encoder frozen and train only the decoder, on normal golf balls.

  - Model: golf.models_mae.mae_vit_base_patch16 (ViT-B/16 with 224x224 RGB input and a decoder of 8
    blocks of width 512), with small edits so it works with newer timm/numpy and non-RGB images.
  - Starting weights: Meta's released encoder and decoder (mae_visualize_vit_base.pth). With
    --random-decoder the encoder is still pretrained, but the decoder starts from random weights.
  - Frozen: the patch embedding, cls token, encoder blocks and encoder norm. Trained: everything named
    decoder_*, and mask_token.
  - Data: the cleaned crops with golf.dataset's flips and brightness changes, resized to 224, copied to 3
    channels and normalized with ImageNet statistics.
  - Loss: MAE's MSE on the masked patches, counted only on ball pixels.
  - Optimizer: AdamW with betas (0.9, 0.95) and a fixed learning rate. Training stops early once the
    validation loss (measured with fixed masks) stops improving.

The model is saved to checkpoints/vitmae-base-decoder[-random|-zero-shot]-e<epochs>[-<tag>]/best.pth,
which eval_vitmae.py can score, and the wandb run gets the same name. The e<epochs> part is the --epochs
limit; early stopping may end the run sooner (epochs_run in the summary says when).

The run logs to the team wandb (ENTITY/PROJECT from golf/common.py, group "vitmae-base"):
  - the train and val loss of every epoch
  - the defect scores, computed with golf.sized_eval the same way as eval_vitmae.py
  - Daniel's four-row reconstruction grid, plus the same balls once per defect size
    (reconstructions_size_*)
  - MSE/SSIM results against defect sizes 1-5 (by_size/*)
  - every test ball's scores (ball_scores) and pictures (ball_images/*) at every size, also saved as
    balls.csv and balls/*.png next to the checkpoint
--no-wandb turns logging off; WANDB_MODE=offline logs locally without uploading.

uv run scripts/vitmae/train_vitmae_base.py [--epochs 40] [--random-decoder] [--tag T]
uv run scripts/vitmae/train_vitmae_base.py --zero-shot     # score Meta's decoder as released, no training
"""
import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from PIL import Image
from torch.utils.data import DataLoader

import golf.metrics as ev
from golf import models_mae
from golf.common import ENTITY, PROJECT, ROOT
from golf.dataset import golf_balls, loader
from golf.sized_eval import (MEAN, STD, Frozen, Reconstructor, evaluate_sizes, fixed_rng, make_grid,
                             make_size_grids)

CKPT_URL = "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth"


def is_decoder(name):
    return name.startswith("decoder_") or name == "mask_token"


def build_model(random_decoder=False):
    model = models_mae.mae_vit_base_patch16()
    ck = ROOT / "checkpoints" / "mae_visualize_vit_base.pth"
    if not ck.exists():
        ck.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file(CKPT_URL, str(ck))
    sd = torch.load(ck, map_location="cpu", weights_only=True)["model"]
    if random_decoder:
        own = model.state_dict()
        sd = {k: own[k] if is_decoder(k) else v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    for name, q in model.named_parameters():  # the decoder's sin-cos position embedding stays fixed, as in MAE
        q.requires_grad_(is_decoder(name) and name != "decoder_pos_embed")
    return model


def preprocess(x):
    """Turn [N,1,128,128] balls in [0,1] into the [N,3,224,224] ImageNet-normalized input the model
    expects (the same steps as golf.sized_eval.Reconstructor)."""
    x = F.interpolate(x, 224, mode="bicubic", align_corners=False).clamp(0, 1).expand(-1, 3, -1, -1)
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std


def forward(model, img, mask_ratio):
    with torch.no_grad():
        latent, mask, restore = model.forward_encoder(img, mask_ratio)
    return model.forward_decoder(latent, restore), mask


def ball_loss(model, x, ball, mask_ratio):
    img = preprocess(x)
    pred, mask = forward(model, img, mask_ratio)
    ball = F.interpolate(ball, 224, mode="nearest").expand(-1, 3, -1, -1)
    w = model.patchify(ball) * mask[..., None]  # only pixels that are inside the ball and in a masked patch
    return ((pred - model.patchify(img)) ** 2 * w).sum() / w.sum().clamp(min=1)


@torch.no_grad()
def val_loss(model, ds, dev, mask_ratio):
    model.eval()
    total = n = 0
    with fixed_rng(dev):
        for x, ball in DataLoader(ds, 64):
            total += ball_loss(model, x.to(dev), ball.to(dev), mask_ratio).item() * len(x)
            n += len(x)
    return total / n


@torch.no_grad()
def save_grid(model, ds, dev, mask_ratio, path, k=8):
    """Save a picture with three rows: the original balls, the patches the model could see, and the
    reconstruction (the visible patches plus the predicted ones)."""
    model.eval()
    x, ball = (torch.stack(t).to(dev) for t in zip(*(ds[i] for i in range(k))))
    with fixed_rng(dev):
        img = preprocess(x)
        pred, mask = forward(model, img, mask_ratio)
    m = model.unpatchify(mask[..., None].expand_as(pred))  # 1 = masked
    ball = F.interpolate(ball, 224, mode="nearest")[:, 0]
    to_gray = lambda t: ((t * torch.tensor(STD, device=t.device).view(1, 3, 1, 1)
                          + torch.tensor(MEAN, device=t.device).view(1, 3, 1, 1)).mean(1).clamp(0, 1))
    recon = img * (1 - m) + model.unpatchify(pred) * m
    rows = [to_gray(img), to_gray(img) * (1 - m[:, 0]), to_gray(recon) * ball]
    rows = [torch.cat(list(r), dim=1) for r in rows]
    Image.fromarray((torch.cat(rows).cpu().numpy() * 255).astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--random-decoder", action="store_true", help="train the decoder from random init")
    p.add_argument("--zero-shot", action="store_true", help="evaluate Meta's decoder without training")
    p.add_argument("--out", help="folder under checkpoints/ "
                                 "(default vitmae-base-decoder[-random|-zero-shot]-e<epochs>[-<tag>])")
    p.add_argument("--run-name", help="wandb run name (default: the output folder's name)")
    p.add_argument("--tag", help="added to the default output folder and as a wandb tag, so a rerun "
                                 "doesn't overwrite an earlier checkpoint")
    p.add_argument("--entity", default=ENTITY, help="wandb account or team (default: the team's)")
    p.add_argument("--project", default=PROJECT, help="wandb project (default: the team's)")
    p.add_argument("--no-ball-images", action="store_true",
                   help="log every test ball's scores but not its input/restoration/error images")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if a.zero_shot and a.random_decoder:
        p.error("--zero-shot needs the pretrained decoder (not --random-decoder)")
    if a.zero_shot:
        a.epochs = 0
    if not a.out:
        a.out = "vitmae-base-decoder" + "-random" * a.random_decoder + "-zero-shot" * a.zero_shot
        a.out += f"-e{a.epochs}" + (f"-{a.tag}" if a.tag else "")

    run = wandb.init(entity=a.entity, project=a.project, group="vitmae-base", name=a.run_name or a.out,
                     job_type="zero-shot" if a.zero_shot else "train", config=vars(a),
                     tags=[a.tag] if a.tag else None, mode="disabled" if a.no_wandb else None)

    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "checkpoints" / a.out
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(a.random_decoder).to(dev)
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not is_decoder(k)}
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    train, val = loader("train", a.batch_size), golf_balls("val")
    print(f"device {dev}  train {len(train.dataset)}  val {len(val)}  trainable {sum(q.numel() for q in params) / 1e6:.1f}M"
          f"  frozen {sum(v.numel() for v in frozen.values()) / 1e6:.1f}M", flush=True)

    run.summary.update({"decoder_params": sum(q.numel() for q in params), "device": dev})

    def save(epoch):
        torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(a)}, out / "best.pth")

    best, best_epoch, stale, epoch = val_loss(model, val, dev, a.mask_ratio), 0, 0, 0
    print(f"epoch   0  val {best:.5f}", flush=True)
    run.log({"epoch": 0, "val_loss": best})
    save(0)
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = n = 0
        t0 = time.time()
        for x, ball in train:
            loss = ball_loss(model, x.to(dev), ball.to(dev), a.mask_ratio)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(x), n + len(x)
        v, secs = val_loss(model, val, dev, a.mask_ratio), time.time() - t0
        print(f"epoch {epoch:3d}  train {total / n:.5f}  val {v:.5f}  ({secs:.0f}s)", flush=True)
        run.log({"epoch": epoch, "train_loss": total / n, "val_loss": v, "epoch_s": secs})
        if epoch % 10 == 0:
            save_grid(model, val, dev, a.mask_ratio, out / f"recon_e{epoch:03d}.png")
        if v < best:
            best, best_epoch, stale = v, epoch, 0
            save(epoch)
        elif (stale := stale + 1) >= a.patience:
            print("early stop")
            break

    model.load_state_dict(torch.load(out / "best.pth", map_location=dev, weights_only=True)["model"])
    now = model.state_dict()
    assert all(torch.equal(v, now[k]) for k, v in frozen.items()), "encoder changed"
    save_grid(model, val, dev, a.mask_ratio, out / "recon_best.png")
    print(f"encoder unchanged  best val {best:.5f}  saved {(out / 'best.pth').relative_to(ROOT)}")

    run.summary.update({"best_val_loss": best, "best_epoch": best_epoch, "epochs_run": epoch,
                        "checkpoint": f"{a.out}/best.pth"})
    ev.Defective = Frozen  # use the seeded scuff noise (golf.sized_eval.Frozen), as eval_vitmae.py does
    recon = Reconstructor(model).to(dev).eval()
    scores = ev.evaluate(recon, dev)
    # use run.log, not just the summary: wandb only draws charts for logged metrics
    grid, size_grids = make_grid(recon, dev), make_size_grids(recon, dev)
    grid.save(out / "grid.png")
    for size, g in size_grids.items():
        g.save(out / f"grid_size{size}.png")
    run.log({**scores, "reconstructions": wandb.Image(grid, caption="normal / recon / defective / recon"),
             **{f"reconstructions_size_{size}": wandb.Image(  # no "/", so it stays in the Media section
                 g, caption=f"size {size}: normal / recon / defective / recon") for size, g in size_grids.items()}})
    # put defect size (1-5) on the x-axis: one line chart per MSE/SSIM metric
    run.define_metric("defect_size")
    run.define_metric("by_size/*", step_metric="defect_size")
    balls = []
    for row in evaluate_sizes(recon, dev, balls=balls, folder=None if a.no_ball_images else out / "balls"):
        run.log(row)
    # one row for every test ball at every size (size 0 = the normal ball)
    with open(out / "balls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, balls[0].keys())
        w.writeheader()
        w.writerows(balls)
    # numbers only; the pictures go in separate panels below, so the table works even if they don't load
    columns = [k for k in balls[0] if k != "image"]
    run.log({"ball_scores": wandb.Table(columns=columns, data=[[b[k] for k in columns] for b in balls])})
    if not a.no_ball_images:  # one panel per size; wandb shows ~100 images per step, so spread them out
        per_size = {}
        for b in balls:
            per_size.setdefault(b["size"], []).append(b)
        for start in range(0, len(per_size[0]), 100):
            run.log({f"ball_images/{f'size_{size}' if size else 'normal'}": [
                wandb.Image(str(out / "balls" / b["image"]),
                            caption=f"ball {b['ball']}: input / recon / error, mse mean {b['mse mean']:.4f}, "
                                    f"ssim mean {b['ssim mean']:.3f}") for b in rows[start:start + 100]]
                for size, rows in per_size.items()})
    run.finish()


if __name__ == "__main__":
    main()
