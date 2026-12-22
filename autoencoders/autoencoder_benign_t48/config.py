"""Settings of one run; written to `config.json` in the run folder.

Every training setting equals `autoencoders/autoencoder_benign_t32`'s; only the input (T48_benign), the window length (48) and
the evaluation splits differ.
"""

from __future__ import annotations

import dataclasses

DATA_DIR = "src/data/encoder_input/benign_gridsybil/T48_benign"
RUNS_DIR = "autoencoders/autoencoder_benign_t48/runs"
CACHE_DIR = "autoencoders/autoencoder_benign_t48/cache"
SEQ_LEN = 48
N_FEATURES = 13
TOTAL_PARAMS = 71_741
BENIGN_TEST_SPLIT = "test"
ATTACK_TEST_SPLIT = "test_gridsybil"
EVAL_SPLITS = (BENIGN_TEST_SPLIT, ATTACK_TEST_SPLIT)


@dataclasses.dataclass(frozen=True)
class AutoencoderConfig:
    """Every setting of a run.

    Attributes:
        data_dir: T48_benign encoder input (read only; train / val / test fixed on disk by sender vehicle).
        runs_dir: parent of the run folders.
        cache_dir: decoded shards as .npy (gitignored); "" disables the cache.
        seq_len, n_features: window shape (48 x 13).
        latent_dim: size of z.
        lr, weight_decay: Adam.
        batch_size: training batch size.
        max_epochs: upper bound on epochs.
        patience: early stopping on validation loss (epochs without improvement).
        plateau_factor, plateau_patience: ReduceLROnPlateau on validation loss.
        min_delta: relative validation-loss decrease needed to count as an improvement (resets early stopping).
        grad_clip: max global gradient L2 norm (the logged norm is the pre-clip value).
        threshold_quantiles: quantiles of the validation scores used as alarm thresholds.
        mahalanobis_max_cond: condition number above which the z covariance is shrunk towards a scaled identity.
        mahalanobis_shrinkage: shrinkage weight applied in that case.
        seed: weights and batch order.
        device: "auto" (mps > cuda > cpu) or an explicit torch device.
        eval_batch: batch size for validation and scoring.
        workers: processes that decode the JSON shards.
        log_feature_error: also write `feature_history.jsonl` (per-feature train / val masked MSE per epoch) into a
            run folder of its own (`seed<k>_featlog`); off by default.
    """

    data_dir: str = DATA_DIR
    runs_dir: str = RUNS_DIR
    cache_dir: str = CACHE_DIR
    seq_len: int = SEQ_LEN
    n_features: int = N_FEATURES
    latent_dim: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 10
    plateau_factor: float = 0.5
    plateau_patience: int = 5
    min_delta: float = 1e-4
    grad_clip: float = 1.0
    threshold_quantiles: tuple[float, ...] = (0.95, 0.99)
    mahalanobis_max_cond: float = 1e6
    mahalanobis_shrinkage: float = 0.01
    seed: int = 0
    device: str = "auto"
    eval_batch: int = 4096
    workers: int = 8
    log_feature_error: bool = False

    @property
    def run_id(self) -> str:
        """Run folder name, e.g. `seed0` (`seed0_featlog` with per-feature logging)."""
        return f"seed{self.seed}" + ("_featlog" if self.log_feature_error else "")

    def to_dict(self) -> dict:
        """JSON-ready settings."""
        d = dataclasses.asdict(self)
        d["threshold_quantiles"] = list(self.threshold_quantiles)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "AutoencoderConfig":
        """Inverse of `to_dict`."""
        d = dict(d)
        if "threshold_quantiles" in d:
            d["threshold_quantiles"] = tuple(d["threshold_quantiles"])
        return cls(**d)
