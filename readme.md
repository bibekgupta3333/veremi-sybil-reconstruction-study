# VeReMi-Extension Sybil detection

Code and results for *When Does Reconstruction Detect a Sybil? Sequence Length and Ghost Detection on VeReMi-Extension*.

[Hugging Face dataset](https://huggingface.co/datasets/bibekgupta3333/veremi-sybil-reconstruction-study) · [Results and CSV downloads](docs/supplement.html) · [Experimental protocol](docs/protocol.md) · [Dataset guide](huggingface/README.md)

## Repository layout

| Directory | Purpose |
|---|---|
| [src/pipeline](src/pipeline/README.md) | Build receiver traces, sender splits and window features |
| [src/baselines](src/baselines/README.md) | Score length, physical consistency and classical baselines |
| [autoencoders](autoencoders/README.md) | Train and evaluate ConvAE, masked MLP and TabResNet models |
| [src/model](src/model/README.md) | Run TimesNet pretraining, random initialization, Mix10 and reference-bank comparisons |
| [experiments](experiments/controls/README.md) | Compare training regimes, prefix caps and grouping methods |
| [analysis](analysis/README.md) | Recalculate operating points, confidence intervals and transfer scores |
| [huggingface](huggingface/README.md) | Verify and restore selected dataset archives |
| [docs](docs/) | Inspect the protocol, figures and offline tables |
| [tools](tools/) | Check numerical consistency without downloading the dataset |

This repository accompanies a study of four Sybil attack families in two simulated traffic periods. It separates the information carried by sequence length from reconstruction error, compares ghost and genuine tracks, and tests how a contaminated reference bank changes nearest-neighbor scores.

## Start with the evidence

Open the supplement locally to inspect and download 13 tables. Run the following from the repository root with Python 3.11 or newer. The check needs no packages, account, network, dataset or GPU.

```sh
python3 tools/verify.py
```

It checks the embedded CSVs, recomputes control means and sample standard deviations, and checks the retained sender overlaps, diagnostic recall, bank means and transfer results. These are consistency checks on the released measurements. To verify values against saved scores, follow the dataset guide.

For additional manuscript checks, the following commands use the CPU analysis environment. Keep Python assertions enabled.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/evaluation/check_tables.py
python -c 'import runpy; runpy.run_path("analysis/statistics/verify.py")["check_tables"]()'
```

## Locate an experiment

| Paper result | Evidence and implementation |
|---|---|
| Table 1, window populations | [Trace preparation and window definitions](src/pipeline/README.md) |
| Tables 2–3, GridSybil and rotating attacks | [ConvAE and masked models](autoencoders/README.md), [physical and length baselines](src/baselines/README.md), [score audit](analysis/evaluation/audit/) |
| Figure 1, length dependence | [Figure and inputs](docs/figures/) |
| Table 4, average precision and recall | [Operating points](analysis/evaluation/operating/), [pooled and within-fold results](analysis/statistics/folds.csv) |
| Table 5, ghost and genuine tracks | [Subgroup decomposition](analysis/statistics/decomposition.csv) |
| Tables 6–7, TimesNet and reference banks | [Training and scoring](src/model/README.md), [per-seed metrics](analysis/statistics/mix10_evaluation/), [paired intervals](analysis/statistics/banks.csv) |
| Common cohort, prefix caps, projection and receiver controls | [Paired experiments](experiments/controls/README.md), [sender overlap](analysis/statistics/overlap.csv), [transfer](analysis/statistics/transfer.csv) |

## Interpret the comparisons

- T32 caps windows at 32 messages. On DoSRandom, pooled metadata-only recall at 1% FPR is 0.176 and within-fold recall is zero. Adding ConvAE reconstruction yields 0.987 under both evaluations. These supervised diagnostics use retrospective thresholds.
- The fixed-budget head scores 0.318 AUROC on the full DoSRandom cohort. The jointly held-out comparison uses 45,448 benign and 152,596 attack windows and yields 0.726 for the original head and 0.322 for the fixed-budget head. Sender exclusion does not eliminate all similar trajectories.
- The TimesNet comparison uses three seeds. The crossed reference-bank experiment uses seeds 1 and 2. Sender-bootstrap intervals condition on the fitted runs. The main grouping uses physical sender information. Only the designated receiver controls use receiver-observable grouping.

## Download the data

From a clean checkout, use Python 3.11 or newer to download, verify and extract the [public dataset](https://huggingface.co/datasets/bibekgupta3333/veremi-sybil-reconstruction-study) in one command. No login is required.

```sh
python3 huggingface/download.py
```

Allow about 70 GB of free space. Append `paired cohort` for the paired controls only, or `--download-only` to cache the compressed files without extracting them.

## Recalculate or retrain

Use a disposable working copy for [score recalculation](analysis/README.md), which rewrites result CSVs. Keep a pristine copy for comparison. The code and aggregate tables are separate from the derived dataset. No original account or hard-coded storage endpoint is required.

For model tests, install `requirements-models.txt` in the environment above and run `OMP_NUM_THREADS=1 python -m pytest -q src/model/all_t32_benign/test_model.py`. These pins describe the analysis environment. See the protocol for historical training conditions. Follow the pipeline and model guides in fresh workspaces for full runs.
