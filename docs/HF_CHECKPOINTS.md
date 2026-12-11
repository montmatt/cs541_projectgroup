# Sharing checkpoints on Hugging Face

Trained decoders are shared in the team's Hugging Face org, in the private model repo
[`golf-ball-defect-detection/golf-vitmae-decoders`](https://huggingface.co/golf-ball-defect-detection/golf-vitmae-decoders)
(16 files, about 1.2 GB). The pretrained `mae_visualize_vit_large.pth` is never uploaded: it's Meta's,
and the code downloads it on its own. Everything runs locally; no Colab needed.

1. Get invited to the `golf-ball-defect-detection` org with the **write** role (to download only,
   read is enough).
2. Create a token at https://huggingface.co/settings/tokens (**Fine-grained**, with write access to
   the org's repos), then run `uv run hf auth login` once and paste it.
3. Upload. `--dir` is the folder to push from. With [Google Drive for desktop](https://www.google.com/drive/download/),
   that's the Drive folder the Colab runs saved to (files download on demand, then upload):

```bash
D="$HOME/Library/CloudStorage/GoogleDrive-<you>/My Drive/cs541/checkpoints"   # macOS path
uv run scripts/vitmae/hf_checkpoints.py push --dir "$D" --dry-run   # list what would be uploaded
uv run scripts/vitmae/hf_checkpoints.py push --dir "$D"             # creates the repo on first use
```

Pushing again uploads only new or changed files. Without `--dir`, it uses `checkpoints/`. To download
(`pull` saves into `checkpoints/`, where `evaluate.py --mae` looks):

```bash
uv run scripts/vitmae/hf_checkpoints.py pull --pattern "mae_vit_d8_pretrained_ep100.pt"
uv run scripts/evaluate.py checkpoints/mae_vit_d8_pretrained_ep100.pt --mae
```

Teammates can share their own model family in a separate repo of the same org, e.g.
`push --repo golf-conv-ae --pattern "best.pt"`.

To run the full grid on Google Colab (Drive-backed checkpoints, wandb via Colab Secrets), see [`COLAB.md`](COLAB.md).
