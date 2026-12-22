# VeReMi-Extension Sybil reconstruction study dataset

This companion dataset contains derived receiver traces, window features, split metadata, fitted models, bank indices where retained, and saved scores. It covers GridSybil, DataReplaySybil, DoSRandomSybil and DoSDisruptiveSybil for periods 0709 and 1416. Attack labels identify the physical sender. A positive window may describe its genuine trajectory.

The 33 ZIP files total 10.84 GB compressed. The code release contains the matching SHA-256 manifest and a local restore utility. Download the full snapshot or select individual archives by name. Keep the snapshot outside the working tree or under `.local/hf-dataset/`. All commands below run from the code root using Python 3.11 or newer.

### Download and restore

Use Python 3.11 or newer in a fresh copy of the code. The downloader uses the [public dataset](https://huggingface.co/datasets/bibekgupta3333/veremi-sybil-reconstruction-study) by default. No additional packages or login are needed for a public dataset.

```sh
python3 huggingface/download.py
```

The default revision is [`c62a4f51`](https://huggingface.co/datasets/bibekgupta3333/veremi-sybil-reconstruction-study/tree/c62a4f51edaa41063adc41941c24d6e39b778c2c). The command verifies archives against the bundled manifest and restores files under `src/data/`, `src/runs/` and `experiments/cache/`. Allow about 70 GB for both copies. Interrupted downloads resume where supported. Use `--download-only` to cache archives without extraction. Existing extracted files are protected. To download just the paired controls, append `paired cohort`. Skip the manual extraction commands below when using automatic restoration.

### Folder mapping

| Hugging Face directory | Destination after extraction |
|---|---|
| `src/data/encoder_input/` | Window features at the original input paths |
| `src/data/prepared_data/` and `src/data/cache/` | Receiver traces and T32 alignment arrays |
| `src/runs/autoencoders/` | Baseline checkpoints and scores by model and seed |
| `src/runs/timesnet/` | `src/runs/pretraining/` and `src/runs/evaluation/` |
| `src/runs/analysis/` | Saved scores, flags and controls |
| `src/runs/paired_controls/` and `experiments/cache/` | Paired experiments and cohort arrays |

The local cache accepts nested Hugging Face CLI downloads and flat ZIP collections. Restore each selection once in a clean workspace.

### Verify and replay paired controls

Download paired.zip and cohort.zip for this example. Use a fresh code copy. The first command reads the archives without extracting. The second refuses to replace existing files. The analysis commands need the CPU dependencies in requirements.txt.

```sh
python huggingface/restore.py .local/hf-dataset paired cohort --check-only
python huggingface/restore.py .local/hf-dataset paired cohort
export PYTHONPATH=.
python analysis/statistics/verify.py
python experiments/controls/analyze.py
```

Omit the archive names to verify or restore the full snapshot in a separate clean copy. Check free space before extraction. Load serialized models and NumPy objects only from a trusted snapshot verified against the code manifest.

| Names without .zip | Contents |
|---|---|
| paired, cohort | Paired control inputs, population arrays, seeds 0–2, checkpoints, scores and receipts |
| timesnet_T32_benign and four timesnet_T32_mix10_* archives | Clean and mixed checkpoints, trained and random evaluations, selected run metadata and saved bank comparisons |
| alignment, flags | T32 query alignment arrays, ghost and trajectory overlap indicators |
| oneclass_rescore, other_rescore, simple_baselines, length_controls, metrics | Rescored windows and historical audit inputs |
| baselines, baseline_scores | 120 baseline checkpoints and retained score arrays |
| T5, T10, T20 and T32 with _benign or _benign_grid suffixes, T48, T48_benign, T48_tvt, T64 | Original encoder inputs for the window comparisons |
| T32_mix10_* | Training and validation feature shards for each contaminating attack |
| prepared | Prepared receiver traces and preparation index |

### Scope and provenance

The raw simulator distribution is excluded. Obtain VeReMi-Extension from its authors for a raw rebuild and follow the original dataset terms. To regenerate complete Mix10 evaluation inputs including info shards and test splits, use the pipeline in a fresh workspace. The archived mixed features alone cannot recreate the entire scoring input. Historical seed-0 Mix10 training shard equivalence remains unverified. The bank comparisons use seeds 1 and 2.

The manifest describes this snapshot. The packaging script selects artifacts from the historical experiment layout and filters cloud execution metadata. It is for maintainers with the original workspace. Use restore.py. No script publishes the dataset. Check redistribution permission and access restrictions before distributing derived files.

### Replay TimesNet scores

In another clean copy, restore all five timesnet_T32_* archives plus alignment. Use the same CPU environment and run the following from the repository root.

```sh
python huggingface/restore.py .local/hf-dataset alignment timesnet_T32_benign timesnet_T32_mix10_gridsybil timesnet_T32_mix10_datareplay timesnet_T32_mix10_dosrandom timesnet_T32_mix10_dosdisruptive
python analysis/statistics/report_mix10_evaluation.py
```

The report compares checkpoint hashes, IDs and real row counts before exporting metrics. Its archived clean checkpoints for seeds 1 and 2 use the replicates subdirectory. The fresh training launcher writes directly under the pool directory. Keep fresh runs separate from the archive.
