"""Finetune a decoder on top of the frozen pretrained ViTMAE-Large encoder (golf/vitmae.py),
then evaluate normal vs synthetic-defect test balls with MSE and SSIM scores.

Loss: MSE in ImageNet-normalized pixel space over masked patches ∩ ball pixels (MAE's loss, minus
the background). Early stopping on the same loss over val with fixed masks. The best decoder is
saved to checkpoints/mae_<decoder>_d<depth>_<init>[_<tag>].pt (decoder weights + config only).
The trained grid decoders are on Hugging Face (golf-ball-defect-detection/golf-vitmae-decoders):
`uv run scripts/vitmae/hf_checkpoints.py pull` downloads them into checkpoints/.

Every run logs to the team wandb (entity/project from golf/common.py, group "vitmae-grid"): per-epoch
losses, then all evaluation metrics and a reconstruction grid in the run summary.
--no-wandb skips logging; WANDB_MODE=offline logs locally without uploading.

uv run scripts/vitmae/train_mae.py --decoder vit --init pretrained     # original decoder, finetuned
uv run scripts/vitmae/train_mae.py --decoder vit --zero-shot           # original decoder, no training
uv run scripts/vitmae/train_mae.py --decoder causal --zero-shot        # original weights under the causal mask
uv run scripts/vitmae/train_mae.py --decoder vit --depth 2             # first 2 pretrained blocks
uv run scripts/vitmae/train_mae.py --decoder causal --init random      # prefix-causal, from scratch
uv run scripts/vitmae/train_mae.py --decoder upconv
scripts/vitmae/run_grid.py runs the whole experiment grid.
"""
import argparse
import time

import torch
import wandb
from torch.utils.data import DataLoader

from golf.common import ENTITY, PROJECT, ROOT
from golf.dataset import golf_balls, loader
from golf.metrics import evaluate, get_device, make_grid
from golf.vitmae import build, save_decoder


@torch.no_grad()
def val_loss(model, ds, dev):
    """Masked-patch loss over val with the same masks every call (seeded CPU generator)."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    total = n = 0
    for x, m in DataLoader(ds, 64):
        total += model.train_loss(x.to(dev), m.to(dev), g).item() * len(x)
        n += len(x)
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decoder", default="vit", choices=["vit", "causal", "upconv"])
    p.add_argument("--depth", type=int, default=8, help="transformer decoder blocks (vit/causal)")
    p.add_argument("--init", default="pretrained", choices=["pretrained", "random"])
    p.add_argument("--zero-shot", action="store_true", help="evaluate the pretrained decoder without training")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--eval-mask", default="keep", choices=["keep", "hide"],
                   help="keep: each eval pass keeps 1/4 visible (as in training); hide: hides 1/4")
    p.add_argument("--run-name", help="wandb run name (default: wandb picks one)")
    p.add_argument("--tag", help="added to the checkpoint name and as a wandb tag, so a rerun with other "
                                 "settings (e.g. --tag ep100) doesn't overwrite the earlier checkpoint")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if a.decoder == "upconv":
        a.init = "random"
    if a.zero_shot and a.init != "pretrained":
        p.error("--zero-shot needs pretrained decoder weights (not --init random or --decoder upconv)")

    # entity is explicit so runs land in the team, not the personal default entity
    run = wandb.init(entity=ENTITY, project=PROJECT, group="vitmae-grid", name=a.run_name,
                     job_type="zero-shot" if a.zero_shot else "train", config=vars(a),
                     tags=[a.tag] if a.tag else None, mode="disabled" if a.no_wandb else None)

    torch.manual_seed(0)
    dev = get_device()
    model = build(a.decoder, a.depth, a.init, a.mask_ratio, a.eval_mask).to(dev)
    n_params = sum(q.numel() for q in model.decoder.parameters() if q.requires_grad)
    run.summary["decoder_params"] = n_params
    print(f"device {dev}; decoder {a.decoder} depth {a.depth} init {a.init}: {n_params / 1e6:.1f}M trainable")

    if not a.zero_shot:
        name = f"mae_{a.decoder}_d{a.depth}_{a.init}" if a.decoder != "upconv" else "mae_upconv"
        if a.tag:
            name += f"_{a.tag}"
        ckpt = ROOT / "checkpoints" / f"{name}.pt"
        ckpt.parent.mkdir(exist_ok=True)
        config = dict(decoder=a.decoder, depth=a.depth, init=a.init, mask_ratio=a.mask_ratio, eval_mask=a.eval_mask)
        opt = torch.optim.AdamW(model.decoder.parameters(), a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
        train, val = loader("train", a.batch_size), golf_balls("val")

        best, stale = val_loss(model, val, dev), 0
        print(f"epoch   0  val {best:.4f}")
        run.log({"epoch": 0, "val_loss": best})
        save_decoder(model, ckpt, **config)
        for epoch in range(1, a.epochs + 1):
            model.train()
            total = n = 0
            t0 = time.time()
            for x, m in train:
                loss = model.train_loss(x.to(dev), m.to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total, n = total + loss.item() * len(x), n + len(x)
            v, secs = val_loss(model, val, dev), time.time() - t0
            print(f"epoch {epoch:3d}  train {total / n:.4f}  val {v:.4f}  ({secs:.0f}s)", flush=True)
            run.log({"epoch": epoch, "train_loss": total / n, "val_loss": v, "epoch_s": secs})
            if v < best:
                best, stale = v, 0
                save_decoder(model, ckpt, **config)
            elif (stale := stale + 1) >= a.patience:
                break

        model.decoder.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)["state"])
        run.summary.update({"best_val_loss": best, "checkpoint": ckpt.name})
        print(f"\nsaved {ckpt.relative_to(ROOT)}  (best val {best:.4f})")

    # run.log, not just the summary: wandb builds workspace charts only from logged metrics
    # (logging also sets the summary to these values)
    run.log({**evaluate(model, dev),
             "reconstructions": wandb.Image(make_grid(model, dev), caption="normal / recon / defective / recon")})
    run.finish()


if __name__ == "__main__":
    main()
