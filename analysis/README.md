# Recalculating the paper analyses offline

Run from the release root in a writable working copy. Keep a pristine copy for comparison because recalculation replaces the corresponding CSVs. Use Python with assertions enabled. The analysis environment used for checks had Python 3.14, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1 and scikit-learn 1.9.1. No network or model training is required. Use trusted private files only, as some older NumPy arrays require pickle.

The [protocol](../docs/protocol.md) records populations, fingerprints and training details. Paths below are relative to the release root. All nine analysis CSVs are included, along with the clean neighborhood input and four Mix10 summaries. None contain individual window records.

## Recalculate statistics

Mount the original artifacts read-only under `src/data` and `src/runs`. Preserve row order, dtypes, split manifests and seed numbering. Use the corresponding [controls](../experiments/controls/README.md) release for per_seed.csv, summary.csv and audit.json.

| Script | Required private inputs | Outputs under statistics |
|---|---|---|
| intervals.py | Controls cache and scores, mixed evaluation runs and checkpoints, query IDs and masks | controls.csv, banks.csv |
| transfer.py | Controls cache, population and scores, original supervised scores, split metadata and info shards, ghost flags, clean test scores | singleton.csv, overlap.csv, transfer.csv, decomposition.csv |
| folds.py | Simple baseline scores, one-class ConvAE scores, clean TimesNet scores and the included evaluation/operating/aggregate.csv | folds.csv |

```sh
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
A=analysis
python -B "$A/statistics/intervals.py"
python -B "$A/statistics/transfer.py"
python -B "$A/statistics/folds.py"
```

The three commands can run independently. Intervals pair 1,000 period–sender draws across conditions with seed 20261205 and fixed fitted models. Transfer retains both classes only on shared test assignments and checks observed and assigned training and validation keys. Check that all 32 retained overlap counts are zero. The diagnostic refits five sender-grouped folds and checks pooled recall against the operating analysis. Its empirical test thresholds are descriptive.

### Private input layout

- `src/data/experiments/cache/` contains the controls cache. If absent, the loaders use the controls package's `experiments/cache/`. Supply train and val vehicle_key arrays for benign and gridsybil, plus test_benign and all four test attack directories with window_id, vehicle_key, n_messages and link_window_index arrays as applicable.
- `src/runs/paired_controls/` contains population.json and seed0 through seed2 with scores.npz. The optional receipt check needs every file named in the controls audit.
- `src/data/encoder_input/all/{T32_benign,T32_benign_grid}/` contains metadata.json and the original split directories with b32/*_info.json. `src/data/cache/all/T32_benign/` contains test and test_ATTACK directories with ids.json and mask.npy.
- `src/runs/analysis/` mirrors the private analysis output tree. Supply `other_rescore/scores/supervised_t32_{ids,seed0,seed1,seed2,seed3}.npz`, all four `audit/ghost_flags_*.npz`, `oneclass_rescore/T32/seed{0..3}/scores.npz` and `simple_baselines/scores/T32/` with f2md.npz, val.npz, test.npz and test_ATTACK.npz.
- `src/runs/evaluation/all/T32_benign/model-t32b-seed{0..2}/scores/` contains clean split NPZs. For bank comparisons supply `src/runs/evaluation/all/T32_mix10_ATTACK/model-t32m10-ATTACK-seedN/` with summary.json, scores/ and clean_SPLIT.npz and mixed_SPLIT.npz for seeds 1 and 2. Alternatively put each run's MODEL.tgz and MODEL.sha256 under `src/runs/evaluation/all/mix10_archives/` with paths relative to the run inside the archive. Supply matching best.pt files under `src/runs/pretraining/all/T32_mix10_ATTACK/MODEL/`. Use lowercase attack names.

## Additional analyses and limits

Run individual commands as needed with the same shell settings.

```sh
python -B "$A/evaluation/neighbors.py"
python -B "$A/evaluation/operating/run.py"
python -B "$A/evaluation/groups/groups.py"
python -B "$A/evaluation/groups/groups.py" --mixed
python -B "$A/evaluation/groups/audit_senders.py"
python -B "$A/evaluation/audit/audit.py"
python -B "$A/statistics/report_mix10_evaluation.py"
```

- Neighbors uses the included clean_t32_auroc.csv. Operating points and groups also use validation files, random-init scores, `src/runs/autoencoders/` with the original model package/run hierarchy, and `src/runs/analysis/length_controls/knn_scores/` for grouped ConvAE comparisons. Run both group modes before the sender audit.
- The historical baseline audit uses additional lengths, encoder labels, task runs and `src/runs/analysis/metrics/scores/`. It compares against the extracted rounded notebook values in reference.json. Line numbers refer to an earlier manuscript.
- The full Mix10 export replaces four local CSVs under statistics/mix10_evaluation. It additionally requires all clean and mixed runs for seeds 0–2, including random-init evaluations and validation scores. Clean checkpoint directories for seeds 1 and 2 are under `src/runs/pretraining/all/T32_benign/replicates/`. Original seed-0 mixed training shards remain unverified.
- `evaluation/check_tables.py` compares the reference values in `docs/results.tex` with aggregate CSVs. `statistics/verify.py` additionally requires private receipts. Neither rebuilds publication files. The supporting loader modules are excerpts for these analyses. Raw observation processing, model fitting, score generation and original publication packaging are outside this directory. Missing private inputs prevent the affected recalculations. Aggregate CSVs cannot reconstruct sender membership.
