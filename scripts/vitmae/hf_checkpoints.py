"""Upload/download trained checkpoints to the team's Hugging Face org (one model repo per model family).

Default repo: golf-ball-defect-detection/golf-vitmae-decoders, with the decoders saved by train_mae.py
(checkpoints/mae_*.pt). Not uploaded: the pretrained mae_visualize_vit_large.pth (Meta's, CC-BY-NC; vitmae.py
downloads it from Meta). Other model families get their own repo via --repo and --pattern.

uv run scripts/vitmae/hf_checkpoints.py push --dry-run               # what would be uploaded
uv run scripts/vitmae/hf_checkpoints.py push                         # create the repo (private) if needed, upload
uv run scripts/vitmae/hf_checkpoints.py push --dir "$HOME/Library/CloudStorage/GoogleDrive-<you>/My Drive/cs541/checkpoints"
                                                              # ...from the Drive folder the Colab runs saved to
uv run scripts/vitmae/hf_checkpoints.py pull [--pattern "*_ep100.pt"]   # download into checkpoints/
uv run scripts/vitmae/hf_checkpoints.py list
uv run scripts/vitmae/hf_checkpoints.py card                         # re-upload the model card (CARD below) after editing it
uv run scripts/vitmae/hf_checkpoints.py push --repo golf-conv-ae --pattern "best.pt"   # another model family

--dir (default checkpoints/) is the local folder to upload from or download into, so nothing needs Colab:
with Google Drive for desktop, point it at the synced Drive folder. Auth: `uv run hf auth login` once per
machine, or the HF_TOKEN env var. Pushing needs a token with write access to the org.
"""
import argparse
import fnmatch
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from golf.common import ROOT

ORG = "golf-ball-defect-detection"
REPO = "golf-vitmae-decoders"
PATTERN = "mae_*.pt"
CKPTS = ROOT / "checkpoints"
CODE = "https://github.com/montmatt/cs541_projectgroup"  # project repo, linked from the model card

CARD = f"""---
license: cc-by-nc-4.0
tags: [anomaly-detection, mae, vit]
---
# Golf ball defect detection: ViTMAE decoders

Decoders finetuned on normal golf balls on top of Meta's frozen, pretrained
[MAE](https://github.com/facebookresearch/mae) ViT-Large encoder (`mae_visualize_vit_large.pth`, CC-BY-NC 4.0,
not included here; the code downloads it). Each file holds only the decoder weights and the config needed to
rebuild the model (`save_decoder` in `golf/vitmae.py`). File names are
`mae_<decoder>_d<depth>_<init>[_<tag>].pt` (`mae_upconv[_<tag>].pt`); `_ep100` = trained 100 epochs, no tag = 40.

**Code:** [{CODE.removeprefix("https://github.com/")}]({CODE}) (WPI CS541 group project: golf ball defect detection
with autoencoders trained on normal balls). Clone it and run `uv sync`, then load a decoder:

```bash
uv run scripts/vitmae/hf_checkpoints.py pull --pattern "mae_vit_d8_pretrained_ep100.pt"
uv run scripts/evaluate.py checkpoints/mae_vit_d8_pretrained_ep100.pt --mae
```

or in Python: `from golf.vitmae import load_trained; model = load_trained("checkpoints/<file>.pt")`.
Training setup, metric definitions and results for every file: `docs/VITMAE_RESULTS.md` and the README's ViTMAE
section in the [project repo]({CODE}).
"""


def push_card(api, repo_id):
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=repo_id,
                    commit_message="Update model card")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["push", "pull", "list", "card"])
    p.add_argument("--repo", default=REPO, help=f"model repo inside the {ORG} org (default {REPO})")
    p.add_argument("--pattern", default=PATTERN, help=f"file glob inside checkpoints/ (default {PATTERN})")
    p.add_argument("--dir", type=Path, default=CKPTS, help="local folder to push from / pull into (default checkpoints/)")
    p.add_argument("--public", action="store_true", help="push: create the repo public (default private)")
    p.add_argument("--dry-run", action="store_true", help="push: only list the files that match")
    a = p.parse_args()
    repo_id, api = f"{ORG}/{a.repo}", HfApi()

    if a.command == "push":
        if not a.dir.is_dir():
            p.error(f"not a folder: {a.dir}")
        files = sorted(f for f in a.dir.iterdir() if f.is_file() and fnmatch.fnmatch(f.name, a.pattern)
                       and f.name != "mae_visualize_vit_large.pth")  # Meta's CC-BY-NC weights, never shared
        if not files:
            p.error(f"no files matching {a.pattern!r} in {a.dir}")
        for f in files:
            print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.name}")
        print(f"{len(files)} files -> {repo_id}")
        if a.dry_run:
            return
        url = api.create_repo(repo_id, private=not a.public, exist_ok=True)
        if a.repo == REPO and not api.file_exists(repo_id, "README.md"):  # model card, first push only
            push_card(api, repo_id)
        # one commit of exactly the files listed above (not subfolders); unchanged files are skipped
        api.upload_folder(repo_id=repo_id, folder_path=a.dir, allow_patterns=[f.name for f in files],
                          commit_message=f"Upload {a.pattern}")
        print(f"done: {url}")

    elif a.command == "card":
        if a.repo != REPO:
            p.error(f"the model card is written for {REPO}; edit CARD for other repos")
        push_card(api, repo_id)
        print(f"model card updated: https://huggingface.co/{repo_id}")

    elif a.command == "pull":
        api.repo_info(repo_id)  # raise on no access; snapshot_download would silently fall back to local_dir
        snapshot_download(repo_id, allow_patterns=a.pattern, local_dir=a.dir)
        print(f"downloaded {a.pattern!r} from {repo_id} into {a.dir}")

    else:
        for f in api.list_repo_tree(repo_id):
            print(f"{(getattr(f, 'size', 0) or 0) / 1e6:8.1f} MB  {f.path}")


if __name__ == "__main__":
    main()
