# Simple window baselines

Complete the [minimum preprocessing build](../pipeline/README.md) first. Use the shared Python environment with NumPy, scikit-learn and PyTorch. Run sequentially from the release root.

```sh
set -e
python src/baselines/windows.py
python src/baselines/score.py
python src/baselines/f2md_windows.py
python -m src.baselines.evaluate
```

The reader validates and caches T32 and T5 benign-input shards in `src/data/cache/simple_baselines`. Use a fresh cache whenever inputs change. Scores and reference IDs are private under `src/runs/baselines/simple_baselines/scores`. The evaluator joins by window ID, checks real row counts and writes `metrics.json` alongside the scores directory.

* Raw kNN-5 and Isolation Forest share a seed-0 sample of 100,000 benign training windows. Features are flattened with zero padding. Brute-force distances can take considerable time on CPU.
* The reported residual is the mean over valid consecutive pairs at most 1.5 seconds apart, with zero for no valid pair. Length uses the negative real row count.
* The offline F2MD reproduction follows Kamel et al. (2020), VeReMi-Extension and the F2MD framework, using `veins-f2md` revision 3b306aa. See the module headers for source credits and approximations, including ellipse overlap. CaTCh with ThresholdApp at 0.28125 processes the full receiver history. Window scores are flagged fractions. Unmatched messages count as unflagged and are recorded in the F2MD archives.

Point estimates compare each attack separately with benign test windows. Matched AUROC weights lengths represented in both classes by attack count. Recall at each test false-positive cap keeps ties intact and uses test labels retrospectively. The separate validation rule alarms strictly above the benign validation 95th percentile. These scripts do not compute bootstrap intervals or ghost subgroups.
