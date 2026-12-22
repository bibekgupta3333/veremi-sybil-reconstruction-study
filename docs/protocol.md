# Experimental protocol

Paths starting with `src/` refer to the repository root. Analysis paths start at `./`. This record identifies the inputs used for the window experiments. It omits individual assignments, observations and private infrastructure details.

## Input manifests

Each row fingerprints the exact bytes of `src/data/encoder_input/<input>/metadata.json` with SHA-256. Counts are windows on disk before any internal validation holdout. Separate attack tests are ordered GridSybil, DataReplay, DoSRandom, DoSDisruptive. Mixed tests already include GridSybil. A dash means no separate partition.

| Input | Train / validation / test | Separate attack tests | Metadata SHA-256 |
|---|---|---|---|
| `all/T10_benign` | 1033475 / 133974 / 123097 | 52655 / 76338 / 199834 / 199826 | `765e9bffde95d7cbb7b5675deb6de2472bf4e0c446b4b4ad6276d762f1a341f3` |
| `all/T10_benign_grid` | 1575074 / 136109 / 133741 | – | `84695b15ac3cc963bd5d82af1fb7da15b459a6061a92ff8f312ec6a3fe4b57f5` |
| `all/T20_benign` | 640176 / 82897 / 76038 | 34181 / 76283 / 199834 / 199826 | `1a17fe4a14aa5962a9eb140702cbadc1e8f2b682e3afded1067cfc7f0b5e07f4` |
| `all/T20_benign_grid` | 983719 / 84969 / 83826 | – | `54a25de5424c37bf25613b042b5be56ee614cf1e5772c6e39eb6dcdac0ffc810` |
| `all/T32_benign` | 502773 / 65313 / 60142 | 28087 / 76283 / 199834 / 199826 | `d716d2881b39c2f8bd0a917ca8eeb728069bd8bc78b1f219af18224d9d524f3f` |
| `all/T32_benign_grid` | 779087 / 67582 / 67100 | – | `c5e65bd7d5537fc7d2b302dee144b620ef3faa9d7499bf4a3340b1189480204e` |
| `all/T5_benign` | 1843237 / 238931 / 219722 | 91436 / 78040 / 199834 / 199826 | `e94a307889a7fb1969d464180ff4819b497ca30c737f4a9d76a2d9414ce820c5` |
| `all/T5_benign_grid` | 2796619 / 241196 / 236997 | – | `cd80f5c377ae3b735350df8b14121ff26a7cf6570596351f4c91a1f1df070a86` |
| `benign_gridsybil/T48` | 355382 / – / 40469 | – | `cbc8e35c3478ef3e0d34b60b91f2ab3a3ca913b0a3e80c589657ab83fdd5220d` |
| `benign_gridsybil/T48_benign` | 112890 / 13584 / 13405 | 27064 | `2b39128b9ad912c1effc461f1185210cd483a75786aa50d4926e7c62d80c422c` |
| `benign_gridsybil/T48_tvt` | 316050 / 39332 / 40469 | – | `c7866690f4addbf70444d1f205e4c87672c227c13a4e393e8dee3b3c525dd8b9` |
| `benign_gridsybil/T64` | 338001 / – / 38426 | – | `2b559dcdc4093e10acd26d0582da5dca23a7189910024fdb5f02004010787987` |

### Assignment checks

The prepared index `src/data/prepared_data/index.json` has SHA-256 `e46b22ca07a7b93b928df6f7a1b29233f13b712fd2fb41787ce8878d8c31e452`. Metadata includes run-specific fields. For a stable membership check, hash the UTF-8 bytes of `json.dumps({k: sorted(v) for k,v in assignments.items()}, sort_keys=True, separators=(',',':'))` without a newline. Use the complete `split.vehicle_ids` map where present, retaining separate attack keys. For the two train/test-only inputs use keys `train`, `val`, `test` with unique period-colon-sender strings from the info shards, applying the internal holdout below and retaining the full mixed test. Counts show only the three named keys. These hashes check assignments, not feature bytes.

| Assignment | Fit / validation / test senders | Membership SHA-256 |
|---|---|---|
| all/T32_benign | 6011 / 750 / 750 | `fa71af02ec1321de013301adf6e9cc804161631b063027398ed4e81c15bece73` |
| all/T32_benign_grid | 6383 / 564 / 564 | `763bef30f8b8c60550bd65e5e09aa769e783be320f7dd3b1b80fd3d8dab93253` |
| benign_gridsybil/T48_tvt | 4605 / 575 / 575 | `60894b00a737bdb4311cb20aa5817a4f5184156b4a1a006c6d8fd3262293a0aa` |
| benign_gridsybil/T48_benign | 3223 / 402 / 401 | `07c31619940496fbda4e5ad808889910ae3c8041993fe747d166104514bed533` |
| T64 benign fit, split seed 0 | 3263 / 362 / 574 | `eb92fd9590ced61153b2cab06fbe7fc7a03b4c0e4a2ea3fa2ddc50dae87554e8` |
| T64 mixed fit, split seed 0 | 4660 / 518 / 574 | `ff6d005de00c62c8bcaef1a11132557136c1ce5a7a94d2c8c2d95730730ce836` |
| T48 mixed fit, split seed 0 | 4660 / 518 / 574 | `9f8d376663eb771da27391b661b8d044e095d3c2866a1c9071bb17f5069f0ded` |
| T48 mixed fit, split seed 1 | 4660 / 518 / 574 | `953f917fe12edea100c39cf3156ff1c50998202601511ae1424431fa6bebaaf3` |
| T48 mixed fit, split seed 2 | 4660 / 518 / 574 | `45ac8899c8b6a9d0e68554202c0dc94663e7de824282a0ae09b2073c5ed88244` |
| T48 mixed fit, split seed 3 | 4660 / 518 / 574 | `52c1ca1c08c6818a0ee398fc12c9f36cf81334c837b707cfb9a12eef0b7b0263` |

### Split construction and scope

* For T ≤ 32, group senders by (period, physical vehicle) across all eight scenarios. Stratify by period and the set of known codes across families, ignoring unknowns. Traverse sorted strata, shuffling sorted keys with one NumPy `default_rng(0)`. Assign the first max(1, round(fn)) to test, the next equally many to validation and the rest to train. Use f = 0.10 for benign and 0.075 for mixed. The manifests agree exactly within each family across T = 32, 20, 10, 5. Each partitions 7,511 keys without overlap. Assigned counts precede filtering. The benign T32 input has 4,206 / 524 / 525 senders with benign windows. Attack codes 16–19 identify the four separate tests in table order. Mixed training and validation retain benign and GridSybil only. Compare scores within their own test populations. The guarantee concerns senders, not receivers.
* For GridSybil alone, split within period and class with seed 0. T48_tvt (supervised) assigns the first tenth to test and the next tenth to validation. T48_benign (one-class and masked) uses that assignment with separate attack test. T48 (unlabeled) and T64 use 90/10 on disk. Assigned vehicles may have no retained windows. Internal validation takes round(10% of sorted unique training senders). T48 unlabeled uses NumPy default_rng(run seed).choice without replacement, yielding 320,168 / 320,407 / 322,197 / 320,501 fit windows for seeds 0–3. T64 uses the first tenth of default_rng(0).permutation after selecting the appropriate pool, yielding 107,924 benign or 304,733 mixed fit windows.
* The four contamination conditions use `src/pipeline/all/encoder_input_T32_mix10.ipynb`. Keep the benign assignment and tests. For each attack use one default_rng(0) over sorted candidates, train then validation, sampling without replacement. Add 55,864 and 7,257 windows respectively to make 10% of each final pool. Refit normalization and both embedding scorers on mixed training, select checkpoints and thresholds on mixed validation. Use the actual mixtures despite generic benign-only wording in run notes.

| Mix10 input | Original metadata SHA-256 from seed-0 training env.json |
|---|---|
| GridSybil | `b45edc5cb3699d9770df00a7fe1de54e5035a12ab3291a09778a0b995b0a7c9d` |
| DataReplay | `5e14a7663f8e0ea3787bcd507cf454dffb87c501ee6be640add83af8185bc5d9` |
| DoSRandom | `b1ba0d307fa995825436c4351c315481b5a26b055bd377401d671e06176f8914` |
| DoSDisruptive | `f6d475238e2712027c67631cdf9764f7bccbefda3dd3b6c542e68665f7a8a858` |

## Preprocessing and normalization

Follow `src/pipeline/input_representation.ipynb` and the corresponding encoder-input notebook. VeReMi-Extension supplies 23,032 receiver files and 20,364,658 received messages over 0709 and 1416. Order each (receiver file, pseudonym, true sender) link by reception. True sender is privileged grouping information. Sender labels apply within scenario, including genuine beacons of attackers. For the ghost analysis use the genuine pseudonym from the audit to separate own-track positives, retaining all benign negatives.

In column order use claimed position, receiver position, claimed velocity, receiver velocity, claimed acceleration (each x then y), Euclidean range, wrapped atan2 bearing of claimed minus receiver position, and natural log of the reception gap in seconds floored at 0.001. Compute gaps before cropping. Start at offsets 0, T, 2T, retaining even a one-message tail. Right-pad with zeros and use a binary prefix mask. Exclude identifiers, absolute time and labels from features.

Apply the manifest's feature means and standard deviations to real rows, excluding padding and undefined link-first gaps from fitting. Encode missing gaps as zero **after** scaling. A later crop keeps its incoming gap. The T32 reconstruction pipeline rounds log gaps and standardized values to four decimals. Use the on-disk training population for each input. In particular, T64 uses the same mixed scaler for all regimes, fitted on 6,254,154 real rows before benign filtering and internal validation. T48 unlabeled also includes later validation rows in scaling. These are limitations of a strict fit-only interpretation. T48_benign and T48_tvt use separate training statistics (2,115,104 and 5,560,743 rows).

TimesNet reverses stored scaling and applies the run's training transform. For claimed x, claimed y and range, use z = (x − median)/max(IQR, 10⁻⁶). Beyond |z| = 5 replace z by sign(z) × [5 + log1p(|z| − 5)]. Keep ordinary standardization elsewhere and zero the padding again. Reuse fitted parameters at evaluation.

## Training and score selection

### Autoencoders

Use seeds 0–3. The ConvAE takes 13 channels plus mask, three width-3 convolutions (32, 64, 64), batch normalization, ReLU, a 16-dimensional latent and transposed-convolution decoder. Use two stride-2 stages for T ≥ 20, one at 10 and none at 5. Minimize real-cell MSE on benign or mixed windows. Supervision adds a 16→32→1 ReLU head with dropout 0.2 and binary cross-entropy weighted on positives by fit negatives/positives. Select minimum validation reconstruction loss for one-class and unlabeled models and maximum validation AUROC for supervised models. Score by real-cell MSE, latent Mahalanobis distance or sigmoid head probability.

Masked models flatten 13T cells and append T mask entries. Use TabMlp (64, 16) or TabResnet (64, 32, 16) with dropout 0.1 and mirrored decoder. Independently zero real cells with probability 0.2. Divide each hidden squared error by the feature's unbiased batch variance over real rows (zero variance falls back to absolute mean, then 1). Sum per window, divide by hidden count plus 10⁻⁹ and average windows. Select by validation masked MSE. For scoring, permute the 13T positions with NumPy default_rng(20261117), assign permutation ranks modulo five and hide each in turn. Sum unweighted hidden squared errors over all passes and divide by real-cell count. Padding never contributes.

Batch 256, initial learning rate 0.001, Adam with weight decay 10⁻⁵ for ConvAE and AdamW with decay 0.01 for masked models. Halve learning rate on plateau. Early stopping patience 10, maximum 300 epochs (supervised 100), with patience 5 for T64 one-class and masked. Use package-specific schedules in saved configs. T32 ConvAE uses plateau patience 5 and minimum improvement 0.0001. Fit Gaussian scores on training latents. ConvAE T64 and unlabeled T48 use covariance ridge 10⁻⁶. The conditional shrinkage rule elsewhere replaces C by 0.99C + 0.01 tr(C) I/d when condition number exceeds 10⁶.

### TimesNet at T32

Use `src/model/all_t32_benign/timesnet/{views,losses,base_data,train,evaluate,scoring}.py`. Four blocks, width 128, feed-forward width 64, three kernels, top three periods, dropout 0.1. Use seeded CPU draws. Continuous intervals below are uniform.

1. Generate two independent views. In physical units translate both positions by the same vector of length 3–5 m and angle 0–2π. Draw s in [0.95,1.05], multiply both velocities by s and claimed acceleration by s², subtract log(s) from log gap. Normalize and keep a contiguous ceil(uniform(0.8,1) × n) rows with uniform feasible start. Preserve gaps and repad.
2. On view one with at least two rows, choose with equal probability a random subset of round(0.25n) rows or a contiguous block of round(uniform(0.2,0.3) × n) rows, minimum one, using the cropped length. Reconstruct hidden rows only. Pair this masked view with unmasked view two for NT-Xent (temperature 0.1), requiring both lengths ≥ 4 and at least two eligible windows. Exclude negatives sharing scenario, run and pseudonym.
3. Separately use original windows of length ≥ 4. With probability 0.5 inject one of three equiprobable violations from a uniform zero-based index 1 through n−2 to the end. Redirect speed and turn draws to a jump when mean claimed speed is below 2 m/s. P1 translates claimed position by 50–150 m at uniform angle and recomputes range and bearing. P2 multiplies claimed velocity by 2–3 or 0.2–0.5 with equal probability. P3 rotates claimed velocity and acceleration by 90–180° with random sign. Use three binary losses.
4. Divide each loss by its running mean, frozen after its first 200 finite observations. Weight reconstruction 1 and each other term 0.3. AdamW, length buckets, batch 256, learning rate 0.001, 500 warm-up steps then cosine decay, decay coefficient 0.05, gradient norm cap 1. Select minimum joint loss on 8,192 validation windows, patience 5, cap 20 epochs.

Freeze the best checkpoint. Mean-pool real hidden states. Fit Mahalanobis on training embeddings and use one minus mean cosine similarity to five nearest of 200,000 sampled training embeddings. The evaluator saves k = 5, 10, 20. Report k = 5 consistently across attacks and random initialization. This reporting choice does not establish preregistration. Average four seeded hidden-row MSE passes, filling undefined singleton errors with the median defined validation error. Evaluation batch 1,024. Use corresponding seeds 0–2 for clean and random-init runs. The Mix10 comparison pairs seeds 0–2 within each attack. Seed 0 predates regeneration of the encoder inputs. For each attack, all three runs agree on fitted feature scaling, training and validation sample counts and planned updates. All saved evaluations use the same test IDs and lengths. We could not establish byte identity of the original training shards, so the supplement also reports the comparison using only seeds 1 and 2.

For seeds 1 and 2 we cross the clean and mixed encoder checkpoints with two 200,000-window kNN-5 banks. Each encoder uses its own fitted scaling on the same query windows. We identify the original 502,773 benign training IDs inside the 558,637-window mixed training pool and restore their original order for the clean bank. We sample without replacement with the same seed in each pool. Benign membership is privileged information used for diagnosis. The encoder comparison includes changes to normalization and checkpoint selection. It cannot isolate a single pretraining objective.

For seeds 1–2 the GPU computes exact top-k cosine neighbors in float32 with TF32 disabled. For each scored split the worker compares 16 evenly spaced scores to CPU output within absolute tolerance 0.000002. The report recomputes AUROC and average precision from the stored scores. Test recall at each cap uses a strict greater-than comparison against the first excluded benign score in descending order, without splitting ties or interpolating. Validation thresholds apply the same rule to the unlabeled mixed validation set. The resulting alarm budget does not guarantee the same test FPR.

### Simple scores and offline F2MD

Use the one-class T32 and T5 windows. The kinematic residual averages ‖pᵢ − pᵢ₋₁ − vᵢ₋₁ Δt‖ in metres on adjacent real rows within a window with 0 < Δt ≤ 1.5 s. Undo standardization and exponentiate the current log gap. Score zero if no pair qualifies. For raw-window kNN use mean Euclidean distance to five nearest neighbors on flattened standardized features including zero padding, without mask. Use 100,000 benign train windows drawn without replacement by NumPy default_rng(0). Use the same sample for Isolation Forest (200 trees, max_samples 256, random_state 0), scoring by negative score_samples. See `analysis/simple_baselines/score.py`.

The offline port follows veins-f2md revision `3b306aa`, CaTCh with confidence ranges and ThresholdApp. Use `src/baselines/plausibility/config.py` variant `catch`. Flag a message if any decision value ≤ 0.28125. Include range, speed, intersection, position and speed consistency, beacon frequency, position-heading, both position-speed tests and seven Kalman outputs. Sudden appearance is diagnostic only. Proximity and map checks are unavailable offline. Assume passenger-car limits of 70.01 m/s, 2.61 m/s² acceleration and 4.51 m/s² deceleration. Range limit 420 m, beacon interval parameter 0.99 s, 200-node table, 256-sided polygon approximation for ellipses. This is an offline reproduction with assumed vehicle parameters.

Replay each full receiver stream, retaining pseudonym history across window boundaries. Join decisions by pseudonym, sender, message key and receive time rounded to 0.0001 s. Two of 20,364,658 rows lacked matches and defaulted to unflagged. For link slice [kT,kT+n) divide flagged count by n. Use the fraction for the paper even though the analysis also records any-flag. See `analysis/simple_baselines/f2md_windows.py` and `results.md`.

## Evaluation, cross-fitting and sensitivity

Higher scores indicate attack. Align saved scores with the corresponding input before attaching labels. Compare each attack against all benign test windows of that input. Report mean and sample standard deviation of per-seed metrics where repeated. AUROC counts ties as half. Average precision uses the precision at each recall increment.

**Table 4, deterministic test FPR caps.** Follow `analysis/evaluation/operating/run.py`, `methods.md` and `aggregate.csv`. At T32 compare each attack separately with the same 60,142 benign test windows. For each seed and cap q ∈ {0.1%, 1%, 5%}, alarm strictly above the (floor(qB) + 1)th highest of B benign test scores. This selects the last empirical ROC point within budget, maximizing recall without splitting ties. Include the no-alarm point. The 3,107 benign singleton windows tie at the highest length score (5.17%), so length alone has zero recall under all three caps. These retrospective bounds use test labels. The earlier metrics analysis interpolated the test ROC. **The paper uses no ROC interpolation.**

**Validation p99.** Separately fix each threshold with NumPy's linear 0.99 quantile of benign validation scores. Alarm strictly above it, then measure test recall and realized FPR without adjusting the threshold. For GridSybil, F2MD gives 0.674 recall at 0.89% FPR and trained TimesNet kNN-5 gives 0.621 at 1.02%. Average metrics after computing them per seed (four for ConvAE and TabResnet, three for TimesNet). Cross-fitted diagnostics have no validation threshold. Keep calibrated thresholds fixed in test resampling.

Use 1,000 percentile bootstrap replicates (seed 20261205) over pooled period–sender clusters, retaining all their windows. Apply common replicate weights across seeds and paired scores, average seed statistics within replicate and take the 2.5th and 97.5th percentiles. These intervals condition on fitted models. Do not pair unrelated splits. See `analysis/other_rescore/common.py`, `analysis/metrics/metrics.py` for earlier analyses.

**Supervised unseen attacks.** For T32, `analysis/other_rescore/supervised_unseen.py` reverses benign scaling and applies mixed training statistics to real rows, keeping padding and missing first gaps zero. Use analysis/statistics/heldout.py to retain only vehicle keys assigned to test in both manifests for negatives and positives. Exclude all validation assignments, including those without observed validation windows. Compare 45,448 benign windows with 59,496 DataReplay, 152,596 DoSRandom or 152,594 DoSDisruptive windows. No training split changed.

**Incremental score diagnostic.** In `analysis/length_controls/controls.py`, fit separately for each attack versus benign on the evaluation population. Use five-fold StratifiedGroupKFold by period–sender, shuffle enabled, random_state 20261205. On identical folds compare logistic regression on one-hot real length plus link-start indicator (crop 0) with the same regression adding a cubic B-spline of the score (SplineTransformer, five knots, seven columns). Use L2, C = 100, lbfgs, max_iter = 3000. Average tied ranks divided by N and spline features are computed on the pooled pair before folding, a label-free but transductive step. Pool held-out probabilities. Report full minus base AUROC and base minus full log loss in nats/window. Bootstrap fixed predictions, excluding refit variability. These models use test labels in the other folds and measure incremental information, not independent deployment performance.

**Prior weighting sensitivity.** Score length alone by −n. Within each exact n containing both classes, compute AUROC and normalize weights over retained strata. Use attack counts A as primary weights. Earlier controls also used benign counts B, balanced weights AB/(A+B), and A after dropping n < 2 or n < 4. Joint matching uses (n, link start). These change the distribution of lengths or eligible comparisons, not the detector or the overall class prior. The following are the earlier four-seed one-class ConvAE reconstruction means from `analysis/length_controls/results.md`, section A, T32.

| Attack | A | B | Balanced | A, n ≥ 2 | A, n ≥ 4 | Singleton share of A |
|---|---:|---:|---:|---:|---:|---:|
| GridSybil | .740 | .756 | .746 | .759 | .772 | .084 |
| DataReplay | .509 | .441 | .420 | .362 | .313 | .702 |
| DoSRandom | .988 | .996 | .994 | .999 | 1.000 | .888 |
| DoSDisruptive | .716 | .903 | .865 | .990 | .999 | .888 |

Removing singleton windows leaves only about 11% of DoSDisruptive positives. The .990 estimate therefore answers a narrower question. DataReplay moves in the opposite direction.

**Link sensitivity.** In `analysis/metrics/pseudonym_only/`, merge by receiver and pseudonym after filtering to test senders. Distinguish the full-stream merge, which can include non-test senders. In `analysis/metrics/robustness/robust_common.py` rotate benign test links only, at periods 2, 5, 10, 30 or 300 with uniform initial phase, or independently before each subsequent row with probability 0.1. Separately drop each message of both classes with probability 0.1 or 0.3. Use seeds 0–2 and shared deterministic link/row draws for the detector replay and window builder. Recompute gaps and crops, reset missing gaps at new starts, retain original training scalers and frozen detectors. Refit the cross-fitted length/start diagnostic per condition.

## Recorded environments and wall time

Read `env.json`, `config.json` and `summary.json` together. Values below are wall seconds from individual training summaries, excluding separate evaluation. T32 autoencoder examples use seed 0 on macOS arm64 MPS, Python 3.14.5, PyTorch 2.14.1 and NumPy 2.5.3. Package paths are under `src/runs/autoencoders/`. The controls provenance records scikit-learn 1.9.1. Hardware and software differ across runs, so these durations do not isolate accelerator performance.

| T32 package | Best / completed epoch | Seconds |
|---|---:|---:|
| autoencoder_benign_t32 | 151 / 161 | 1168.4 |
| autoencoder_t32 | 206 / 216 | 9157.8 |
| autoencoder_st_t32 | 17 / 27 | 350.3 |
| masked_autoencoder, mlp | 43 / 53 | 264.9 |
| masked_autoencoder, resnet | 138 / 148 | 1754.6 |

Clean TimesNet training records live under `src/runs/pretraining/all/T32_benign/`, using the `replicates/` subdirectory for seeds 1 and 2. Exclude the incomplete top-level seed-1 run. All three selected epoch 20 of 20 with 37,220 updates. Seed 0 used Tesla T4, Python 3.14.5, PyTorch 2.14.1+cu126, NumPy 2.5.3. Seeds 1 and 2 used A100-SXM4 40 GB, Python 3.10.18, PyTorch 2.4.0+cu124, NumPy 1.25.2. Checkpoint digests are recorded in the matching `src/runs/evaluation/all/T32_benign/model-t32b-seed*/summary.json`.

| Seed | Seconds | best.pt SHA-256 |
|---|---:|---|
| 0 | 29449.7 | `b02b833e309459f13f88dec48a7a42387e08d265598786a5a15f591897c712f6` |
| 1 | 39368.3 | `a0250329a1969e04e98e900a4d819197a0197eb14181917e0c96fdcfad7e5121` |
| 2 | 40081.8 | `2bf9c1f5205936ad19c9b1d1fa67b864a2de9dd6ab88137721e5b63702ac976c` |

The simple-baseline report records 104 s for T32 scoring, 132 s for T5, 294 s for the F2MD join and 142 s for analysis. Metadata digests may change after regeneration even for identical assignments. Compare membership hashes and counts before comparing scores. The supplement records existing runs and analyses. It does not claim an independent retraining or provide private inputs.
