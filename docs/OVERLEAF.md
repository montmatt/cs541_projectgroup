# Report (Overleaf sync)

[`report/`](../report) holds the LaTeX paper (`paper.tex`, `paper.bib`, the CS541 style files). It is a squashed [git subtree](https://github.com/git/git/blob/master/contrib/subtree/git-subtree.adoc) of the team Overleaf project, so the files live in this repo and Overleaf is a second remote.

One-time setup per clone:

```bash
git remote add overleaf https://git.overleaf.com/6b144978138a1e6f4c878ef5
```

Overleaf asks for a username and password: use `git` as the username and an Overleaf Git token (Overleaf → Account Settings → Git integration) as the password. The macOS keychain remembers it.

Sync, from the repo root:

```bash
# Overleaf -> repo (do this first, every time)
git subtree pull --prefix=report overleaf main --squash

# repo -> Overleaf
git subtree push --prefix=report overleaf main
```

- Pull before you push. Overleaf rejects a push that isn't a fast-forward.
- Keep commits that touch `report/` separate from code commits. `subtree push` copies their messages to Overleaf.
- Merge any PR that contains a `subtree pull` (or the original import) with GitHub's **Create a merge commit** button, not *Squash and merge* or *Rebase and merge*. Git subtree records which Overleaf version it last synced in that commit's message (`git-subtree-dir:` / `git-subtree-split:`). Squash and rebase rewrite the commit, and then the next `subtree pull` can't find its starting point and can fail or bring in duplicate history. Other PRs can be merged any way you like.
- The simplest workflow is to write in Overleaf and run `subtree pull` before merging to `main`. Push from the repo only when you edited `report/` locally, for example to add figures.

## Editing the report locally

Requires a LaTeX distribution with `latexmk`, e.g. [MacTeX](https://www.tug.org/mactex/) on macOS.

```bash
git subtree pull --prefix=report overleaf main --squash   # start from Overleaf's latest

cd report
latexmk -pdf -pvc -outdir=build paper.tex   # recompiles on every save; Ctrl-C to stop
```

- `-pvc` opens `build/paper.pdf` and rebuilds it on each save, and the viewer reloads it (Preview on macOS).
- `-outdir=build` keeps the PDF and LaTeX's temporary files (`.aux`, `.log`, `.bbl`, …) in `report/build/`, which is gitignored. Always use it. Without it, the build overwrites the `report/paper.pdf` that's checked in, and that copy gets pushed to Overleaf.
- In VS Code, the LaTeX Workshop extension gives a side-by-side preview. Set its output directory to `build` as well.

When it looks right:

```bash
git add report && git commit -m "report: ..."              # report/ only, no code in the same commit
git subtree pull --prefix=report overleaf main --squash    # pick up any Overleaf edits made meanwhile
git subtree push --prefix=report overleaf main
```

Overleaf compiles with its own TeX Live version, so glance at its preview after pushing. If someone edits the same lines on Overleaf meanwhile, the pull ends in an ordinary merge conflict in `report/`.
