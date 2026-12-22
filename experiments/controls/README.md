# Paired Sybil evaluation controls

Test AUROC, mean ± sample SD across seeds 0–2. Seed variation does not measure uncertainty across traffic simulations.
See [protocol](PROTOCOL.md), [individual runs](per_seed.csv) and [aggregate results](summary.csv).

## Common T32 evaluation

Each comparison uses 60,142 benign test windows and one attack population. Only GridSybil enters mixed training.
The reconstruction columns measure masked MSE. The head ranks classifier logits.

| Model and score | GridSybil | DataReplay | DoSRandom | DoSDisruptive |
|---|---:|---:|---:|---:|
| One-class ConvAE, MSE | 0.678 ± 0.003 | 0.412 ± 0.021 | 0.967 ± 0.008 | 0.637 ± 0.017 |
| Mixed ConvAE, MSE | 0.605 ± 0.005 | 0.530 ± 0.008 | 0.972 ± 0.003 | 0.708 ± 0.014 |
| Supervised ConvAE, MSE | 0.608 ± 0.002 | 0.611 ± 0.013 | 0.976 ± 0.005 | 0.772 ± 0.017 |
| Supervised ConvAE, head | 0.916 ± 0.002 | 0.695 ± 0.050 | 0.318 ± 0.038 | 0.738 ± 0.061 |

## Receiver replay on GridSybil

Both protocols process 257,599 benign and 405,921 attack test messages. Each has 15,518 benign windows. The 1,085 merged test keys reduce attack windows from 28,087 to 26,930. No merged group has conflicting labels. The input audit excluded 271 additional links outside the cache cohort in selected traces. The 3,989 receiver–pseudonym keys that span partitions are replayed separately per partition. These are comparisons of pipelines on identical messages, with different windows and independently fitted scaling.

| Training and score | Oracle AUROC | Observable AUROC | Observable minus oracle |
|---|---:|---:|---:|
| mixed, mse | 0.513 ± 0.002 | 0.520 ± 0.002 | +0.006 |
| supervised, mse | 0.515 ± 0.005 | 0.515 ± 0.006 | +0.000 |
| supervised, logit | 0.910 ± 0.002 | 0.904 ± 0.001 | -0.006 |

## Gaussian projection and TimesNet

Cosine kNN-5 with matched reference rows. TimesNet rows come from the existing clean evaluation. The preprocessing differs, so gaps cannot be attributed solely to architecture.

| Model and score | GridSybil | DataReplay | DoSRandom | DoSDisruptive |
|---|---:|---:|---:|---:|
| Gaussian projection | 0.763 ± 0.003 | 0.531 ± 0.017 | 0.765 ± 0.010 | 0.565 ± 0.011 |
| Random TimesNet | 0.840 ± 0.001 | 0.870 ± 0.003 | 0.993 ± 0.001 | 0.906 ± 0.005 |
| Pretrained TimesNet | 0.885 ± 0.001 | 0.836 ± 0.006 | 0.975 ± 0.007 | 0.862 ± 0.004 |

## Prefix length on fixed links

All models use the first prefix of each of 401,986 benign training links and each of 48,188 benign test links. GridSybil contributes 23,166 test links. Repeated crops are absent, so T32 here differs from the common evaluation.

| Model and score | GridSybil | DataReplay | DoSRandom | DoSDisruptive |
|---|---:|---:|---:|---:|
| T5 ConvAE, MSE | 0.654 ± 0.012 | 0.502 ± 0.054 | 0.958 ± 0.009 | 0.643 ± 0.067 |
| T10 ConvAE, MSE | 0.656 ± 0.005 | 0.418 ± 0.027 | 0.939 ± 0.007 | 0.598 ± 0.029 |
| T20 ConvAE, MSE | 0.659 ± 0.006 | 0.408 ± 0.024 | 0.954 ± 0.004 | 0.606 ± 0.020 |
| T32 ConvAE, MSE | 0.655 ± 0.005 | 0.410 ± 0.004 | 0.959 ± 0.001 | 0.611 ± 0.006 |
| T48 ConvAE, MSE | 0.659 ± 0.005 | 0.420 ± 0.019 | 0.961 ± 0.003 | 0.627 ± 0.012 |
| T64 ConvAE, MSE | 0.655 ± 0.004 | 0.418 ± 0.007 | 0.961 ± 0.002 | 0.626 ± 0.013 |

## Reproduction

Run from the release root. The original comparison uses a larger cohort than the paper's transfer stability check. The jointly held-out DoSRandom results are in [transfer.csv](../../analysis/statistics/transfer.csv). Never combine the two cohorts.

For saved scores use the paired bundle and run the last two commands in a disposable copy. The checks require the cohort cache. For retraining, start with a fresh output directory, the prepared receiver traces, both T32 inputs and the three saved clean TimesNet reference index arrays. Each seed needs CUDA. Never reuse a directory containing archived results.

```bash
set -e
export PYTHONPATH="$PWD"
c=experiments/controls
mkdir -p src/runs/paired_controls
python -m experiments.data
python -m experiments.verify_data
python "$c/prepare.py"
python "$c/receiver.py"
python "$c/check_inputs.py"
for seed in 0 1 2; do python "$c/run_seed.py" "$seed"; done
python "$c/analyze.py"
python "$c/check_scores.py"
```

Reanalysis writes per_seed.csv and summary.csv. The historical audit.json pins the original receipts. Changes from independent training should be compared to the archived numbers and kept separate.
