# T32 TimesNet experiments

Run from the release root on Linux with Python 3.11 or newer. Install a PyTorch build for your hardware. Full runs default to CUDA, load entire splits into host memory and search up to 200,000 references per query. Add `--device cpu` to individual commands for CPU execution. The synthetic tests need no dataset or GPU.

```sh
python -m pip install torch numpy scikit-learn psutil pytest
OMP_NUM_THREADS=1 python -m pytest -q src/model/all_t32_benign/test_model.py
python -m src.model.all_t32_benign.paper --help
```

## Private inputs and outputs

Mount prepared features under `src/data` (read-only) and provide writable `src/runs`. Use the T32 benign and T32 Mix10 outputs of the accompanying pipeline. Each pool under `src/data/encoder_input/all/` needs `metadata.json`, feature shards (`<split>/b*/part-?????.json`) and corresponding `_info.json` files for scoring. Existing feature caches under `src/data/cache/all/<pool>` are optional.

- `T32_benign` contains the clean training and validation splits.
- `T32_mix10_<attack>` contains 10% contamination from one attack in train and validation. Keep the original test splits fixed across pools.
- Each pool has train, val, test (benign) and four test_<attack> splits. The attack names are listed in the loop below.

## Reproduce the runs

The following shell loop launches all 15 training runs, their trained and random-init evaluations and eight crossed bank comparisons. Start with empty output directories. For a single clean run, use `python -m src.model.all_t32_benign.paper train --seed 0` followed by the same command with `score` in place of `train`.

```sh
set -e
module=src.model.all_t32_benign.paper
for seed in 0 1 2; do
    python -m "$module" train --seed "$seed"
    python -m "$module" score --seed "$seed"
    for attack in gridsybil datareplay dosrandom dosdisruptive; do
        python -m "$module" train --seed "$seed" --attack "$attack"
        python -m "$module" score --seed "$seed" --attack "$attack"
        if [ "$seed" != 0 ]; then
            python -m "$module" banks --seed "$seed" --attack "$attack"
        fi
    done
done
```

Training uses 32 × 13 windows, four TimesBlocks, width 128, feed-forward width 64, masked reconstruction, physics and contrastive objectives. Inspect `src/runs/pretraining/all/<pool>/<run>/` for config, environment, history and checkpoints. Verify completion of the 20-epoch schedule before using a run. The local launcher sets a 72-hour limit per run.

Scoring uses `best.pt` and the training pool's scaling. It saves reconstruction, Mahalanobis and cosine kNN scores before reading labels. The validation median fills undefined reconstruction scores for windows shorter than two messages. Mix10 uses mixed validation for selection and thresholds. Use only the contaminating attack's test split against benign test for each Mix10 comparison.

Find `summary.json`, `summary.md` and `scores/*.npz` in `src/runs/evaluation/all/<pool>/<run>/`. Random controls use the suffix `-random-init`. For the main kNN result read `metrics.test_<attack>.window.knn_k5.all.auroc` and average over seeds 0–2.

For the bank table, use `banks/summary.json` inside each trained Mix10 evaluation. Each encoder embeds both reference pools with its own scaling. Clean references are matched by training ID in clean order. Both banks sample 200,000 training windows with the run seed. Average each encoder and bank pair's AUROC over seeds 1–2. The comparison also saves per-window scores and checks mixed-encoder mixed-bank scores against the original evaluation.
