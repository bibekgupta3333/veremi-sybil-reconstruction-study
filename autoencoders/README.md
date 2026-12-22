# Window detection baselines

Run from the release root in Bash with Python, PyTorch, NumPy, scikit-learn, matplotlib, pandas, nbformat, nbclient and ipykernel installed. The notebook kernel must use the same environment. The masked models reimplement pytorch-widedeep 1.7.0 in PyTorch. See `autoencoders/masked_autoencoder/model.py` for source credits and padding adaptations.

## Check without data

```bash
python -B -c 'import autoencoders.encoder.train, autoencoders.autoencoder.train, autoencoders.autoencoder_st.train, autoencoders.masked_autoencoder.train'
python -B -m autoencoders.masked_autoencoder.run_all --encoder mlp --windows 5 10 20 32 48 64 --dry-run
```

## Private inputs and outputs

Mount the prepared shards read-only under `src/data/encoder_input/` with their original split directories, metadata and label sidecars. Mount writable private storage at `src/runs/`. Use a fresh output area for new training. Keep each sender split and its fitted scaling intact.

| T | One-class ConvAE and masked models | Unlabeled ConvAE | Supervised ConvAE |
|---|---|---|---|
| 5, 10, 20, 32 | `all/T{T}_benign` | `all/T{T}_benign_grid` | `all/T{T}_benign_grid` |
| 48 | `benign_gridsybil/T48_benign` | `benign_gridsybil/T48` | `benign_gridsybil/T48_tvt` |
| 64 | `benign_gridsybil/T64` | same | same |

For example, T=5 uses `all/T5_benign`. Run this once after mounting to preserve the original paths used by training and analysis. The links keep checkpoints, scores and decoded caches under `src/runs/autoencoders/<package>/`.

```bash
set -e
for script in autoencoders/*/train.py; do
  pkg=${script%/train.py}
  for kind in runs cache; do
    dest=src/runs/$pkg/$kind
    mkdir -p "$dest"
    ln -s "../../$dest" "$pkg/$kind"
  done
done
```

## ConvAE

The following runs all three regimes for seeds 0–3. T64 one-class uses the encoder's AE mode with a 300-epoch cap. The supervised baseline always uses the joint reconstruction and classification model. T48 unlabeled uses the unsuffixed package. The overlap package supplies a shared scoring helper only.

The ten evaluations without a dedicated test CLI use the original notebook calculations. The release removes stored outputs and static comparisons and selects a checkpoint explicitly with `EVAL_SEED` (default 0). The function below executes each notebook in memory from the release root and saves its last result display privately. For full precision use the score arrays or the unrounded variables before the notebook's summary step.

```bash
set -e
evaluate_window_notebook() {
  EVAL_SEED="$1" python - "$2" <<'PY'
import os, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path(sys.argv[1])
nb = nbformat.read(path, as_version=4)
NotebookClient(nb, kernel_name="python3", timeout=None).execute(cwd=str(Path.cwd()))
out = path.parent / "runs" / ("seed" + os.environ["EVAL_SEED"]) / "notebook-results.txt"
out.write_text(nb.cells[-1].outputs[-1].data["text/plain"] + "\n")
print(out)
PY
}

for seed in 0 1 2 3; do
  python -m autoencoders.encoder.train --mode ae --epochs 300 --seed "$seed"
  python -m autoencoders.autoencoder_benign_t48.train --seed "$seed"
  python -m autoencoders.autoencoder_benign_t48.evaluate --seed "$seed"
  for t in 5 10 20 32; do
    python -m autoencoders.autoencoder_benign_t${t}.train --seed "$seed"
    evaluate_window_notebook "$seed" autoencoders/autoencoder_benign_t${t}/*.ipynb
  done

  python -m autoencoders.autoencoder.train --seed "$seed"
  evaluate_window_notebook "$seed" autoencoders/autoencoder/*.ipynb
  python -m autoencoders.autoencoder.evaluate_mahalanobis --run "autoencoders/autoencoder/runs/seed$seed"
  for t in 5 10 20 32 64; do
    python -m autoencoders.autoencoder_t${t}.train --seed "$seed"
    python -m autoencoders.autoencoder_t${t}.evaluate --run "autoencoders/autoencoder_t$t/runs/seed$seed"
  done

  for pkg in autoencoder_st autoencoder_st_t{5,10,20,32,64}; do
    python -m autoencoders."${pkg}".train --seed "$seed"
    if [[ "$pkg" == autoencoder_st_t64 ]]; then
      python -m autoencoders.autoencoder_st_t64.evaluate --run "autoencoders/$pkg/runs/seed$seed"
    else
      evaluate_window_notebook "$seed" autoencoders/"$pkg"/*.ipynb
    fi
  done
done
```

T64 AE training writes test scores directly in `autoencoders/encoder/runs/ae-seed*/`. Optional sibling comparisons in unlabeled evaluations are skipped when executed notebook outputs are absent.

## Masked TabMlp and TabResnet

Both models use benign-selected training windows. The grid runner trains and evaluates four seeds per size. It skips completed runs.

```bash
for encoder in mlp resnet; do
  python -m autoencoders.masked_autoencoder.run_all --encoder "$encoder" --windows 5 10 20 32 48 64 --seeds 0 1 2 3
done
```
