"""Settings of one masked-autoencoder run; written to `config.json` in the run folder.

The model re-implements pytorch-widedeep 1.7.0's encoder-decoder self-supervised pretraining (`EncoderDecoderTrainer`
with `TabMlp` / `TabResnet` encoders, `RandomObfuscator`, `EncoderDecoderLoss`) in plain PyTorch; see `model.py` for the
source lines. The data protocol (splits, early stopping patience, LR schedule) of each window size is the one of the
one-class ConvAE package it is compared with:

    T = 64  autoencoders/encoder (mode ae)        benign_gridsybil/T64, benign train, val = 10% of benign train vehicles
                                          (VehicleSplit, split seed 0), test = benign + GridSybil test
    T = 48  autoencoders/autoencoder_benign_t48   benign_gridsybil/T48_benign, on-disk train / val / test + test_gridsybil
    T = 32  autoencoders/autoencoder_benign_t32   all/T32_benign, on-disk train / val / test + four test_<attack> splits
    T = 20  autoencoders/autoencoder_benign_t20   all/T20_benign  } the T = 32 protocol (same split structure, early stopping,
    T = 10  autoencoders/autoencoder_benign_t10   all/T10_benign  } LR schedule, attack splits); only the data folder, seq_len
    T =  5  autoencoders/autoencoder_benign_t5    all/T5_benign   } and the cache folder change

T = 20 / 10 / 5 (`SMALL_WINDOWS`, added 2026-11-25): their sibling ConvAE packages were written at the same time, so
nothing is copied from them. The protocol numbers are the T = 32 ones, and the decoded-shard cache is this package's own
`autoencoders/masked_autoencoder/cache/T<w>` (same reader `autoencoders.autoencoder_benign_t32.data.WindowDataset`, same windows; the
siblings' cache layout was not fixed yet). Sibling results to compare with (ConvAE AUROC at T = 20 / 10 / 5) are read
from the sibling run files once they exist; none is stored in this package.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

RUNS_DIR = "autoencoders/masked_autoencoder/runs"
N_FEATURES = 13
ENCODERS = ("mlp", "resnet")
WINDOWS = (64, 48, 32)  # the main grid (README results, notebook); run_all default
SMALL_WINDOWS = (20, 10, 5)  # short windows on all/T<w>_benign with the T = 32 protocol (2026-11-25)
ALL_WINDOWS = WINDOWS + SMALL_WINDOWS
SEEDS = (0, 1, 2, 3)
EVAL_MASK_SEED = 20261117  # fixed for every window, run and seed: the deterministic scoring masks
LOGS_NAME = "logs"


def encoder_path(encoder: str, runs_dir: str | Path = RUNS_DIR) -> Path:
    """Folder of every run of one encoder, `<runs_dir>/<encoder>`."""
    if encoder not in ENCODERS:
        raise ValueError(f"encoder must be one of {ENCODERS}, got {encoder!r}")
    return Path(runs_dir) / encoder


def run_path(encoder: str, window: int, seed: int, runs_dir: str | Path = RUNS_DIR, check: bool = False) -> Path:
    """Run folder `<runs_dir>/<encoder>/T<window>-seed<seed>` (`-check` suffix for a capped quick-check run).

    The single place that defines the run layout; train, evaluate, plots, run_all and the notebook all call it.
    """
    return encoder_path(encoder, runs_dir) / (f"T{window}-seed{seed}" + ("-check" if check else ""))


def logs_path(encoder: str, runs_dir: str | Path = RUNS_DIR) -> Path:
    """Folder of the grid logs of one encoder, `<runs_dir>/<encoder>/logs`."""
    return encoder_path(encoder, runs_dir) / LOGS_NAME


def is_finished(run_dir: str | Path) -> bool:
    """True when a run folder holds both `summary.json` (training) and `test_metrics.json` (evaluation)."""
    run_dir = Path(run_dir)
    return (run_dir / "summary.json").is_file() and (run_dir / "test_metrics.json").is_file()


@dataclasses.dataclass(frozen=True)
class WindowProtocol:
    """Data source and early-stopping protocol of one window size (copied from the sibling ConvAE package).

    Attributes:
        seq_len: window length T.
        sibling: the one-class ConvAE package whose splits and caches are reused.
        data_dir: encoder input folder (read only).
        cache_dir: the sibling's decoded-shard cache (read only while valid).
        attack_splits: on-disk attack test splits (T = 64: the attack windows sit in `test` next to the benign ones).
        patience, plateau_patience, min_delta: the sibling's early stopping / ReduceLROnPlateau settings.
    """

    seq_len: int
    sibling: str
    data_dir: str
    cache_dir: str
    attack_splits: tuple[str, ...]
    patience: int
    plateau_patience: int
    min_delta: float


PROTOCOLS = {
    64: WindowProtocol(
        64,
        "autoencoders/encoder (mode ae)",
        "src/data/encoder_input/benign_gridsybil/T64",
        "autoencoders/encoder/runs/cache",
        (),
        patience=5,
        plateau_patience=3,
        min_delta=0.0,
    ),
    48: WindowProtocol(
        48,
        "autoencoders/autoencoder_benign_t48",
        "src/data/encoder_input/benign_gridsybil/T48_benign",
        "autoencoders/autoencoder_benign_t48/cache",
        ("test_gridsybil",),
        patience=10,
        plateau_patience=5,
        min_delta=1e-4,
    ),
    32: WindowProtocol(
        32,
        "autoencoders/autoencoder_benign_t32",
        "src/data/encoder_input/all/T32_benign",
        "autoencoders/autoencoder_benign_t32/cache",
        ("test_gridsybil", "test_datareplay", "test_dosrandom", "test_dosdisruptive"),
        patience=10,
        plateau_patience=5,
        min_delta=1e-4,
    ),
}
for _w in SMALL_WINDOWS:
    # the T = 32 protocol with the new data folder, seq_len and this package's own cache (see the module docstring)
    PROTOCOLS[_w] = dataclasses.replace(
        PROTOCOLS[32],
        seq_len=_w,
        sibling=f"autoencoders/autoencoder_benign_t{_w}",
        data_dir=f"src/data/encoder_input/all/T{_w}_benign",
        cache_dir=f"autoencoders/masked_autoencoder/cache/T{_w}",
    )
del _w


@dataclasses.dataclass(frozen=True)
class MAEConfig:
    """Every setting of a run.

    Attributes:
        window: T (64, 48, 32, 20, 10 or 5); selects the `WindowProtocol`.
        encoder: "mlp" (TabMlp + TabMlpDecoder) or "resnet" (TabResnet + TabResnetDecoder).
        seed: weights, batch order and training masks.
        masked_prob: share of real cells hidden per training step (widedeep `masked_prob`, default 0.2).
        mlp_hidden_dims: TabMlp hidden widths; the last one is z. The decoder mirrors them.
        mlp_dropout: dropout after every TabMlp dense layer (widedeep default 0.1).
        blocks_dims: TabResnet block widths; the last one is z. The decoder mirrors them.
        blocks_dropout: dropout inside every residual block (widedeep default 0.1).
        feed_masked_input: True = the encoder sees the obfuscated input (the masked-autoencoder objective, as in
            widedeep's TabNet path); False = widedeep 1.7.0's literal TabMlp / TabResnet path, where the masked input
            is computed but the encoder receives the clean input (see `model.py`).
        linear_mlp_output: True = the TabMlpDecoder's last layer is a plain Linear; False = widedeep's literal MLP,
            which puts ReLU + dropout after the reconstruction layer too (cannot output negative values).
        n_eval_draws: number of deterministic scoring masks; they partition the T x 13 cells into equal groups,
            so every real cell is hidden exactly once (= round(1 / masked_prob)).
        eval_mask_seed: seed of that partition (fixed constant, not the run seed).
        lr, weight_decay: AdamW (widedeep's default optimizer is `torch.optim.AdamW(params)`: lr 1e-3, wd 0.01).
        batch_size: training batch size (widedeep default 32; 256 here, like the sibling ConvAEs).
        max_epochs, patience, plateau_factor, plateau_patience, min_delta: early stopping / ReduceLROnPlateau on the
            benign val masked-reconstruction MSE (sibling values per window, filled by `for_window`).
        grad_clip: max global gradient norm (0 = off; widedeep does not clip). The pre-clip norm is logged.
        threshold_quantiles: benign val quantiles used as alarm thresholds.
        mahalanobis_max_cond, mahalanobis_shrinkage: `autoencoders.autoencoder_benign_t32.scoring.Mahalanobis` settings.
        device: "auto" (mps > cuda > cpu) or a torch device.
        eval_batch: batch size for validation and scoring.
        workers: JSON decoding processes (only used when a sibling cache is missing).
        runs_dir: root of the run tree; a run lives in `run_path(encoder, window, seed, runs_dir)`.
        max_windows: cap per split for quick checks (0 = all); a capped run gets a `-check` suffix.
    """

    window: int = 32
    encoder: str = "mlp"
    seed: int = 0
    masked_prob: float = 0.2
    mlp_hidden_dims: tuple[int, ...] = (64, 16)
    mlp_dropout: float = 0.1
    blocks_dims: tuple[int, ...] = (64, 32, 16)
    blocks_dropout: float = 0.1
    feed_masked_input: bool = True
    linear_mlp_output: bool = True
    n_eval_draws: int = 5
    eval_mask_seed: int = EVAL_MASK_SEED
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 10
    plateau_factor: float = 0.5
    plateau_patience: int = 5
    min_delta: float = 1e-4
    grad_clip: float = 0.0
    threshold_quantiles: tuple[float, ...] = (0.95, 0.99)
    mahalanobis_max_cond: float = 1e6
    mahalanobis_shrinkage: float = 0.01
    device: str = "auto"
    eval_batch: int = 4096
    workers: int = 8
    runs_dir: str = RUNS_DIR
    max_windows: int = 0

    def __post_init__(self) -> None:
        if self.window not in PROTOCOLS:
            raise ValueError(f"window must be one of {sorted(PROTOCOLS)}, got {self.window}")
        if self.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {self.encoder!r}")
        if not 0.0 < self.masked_prob < 1.0:
            raise ValueError(f"masked_prob must be in (0, 1), got {self.masked_prob}")

    @classmethod
    def for_window(cls, window: int, **changes) -> "MAEConfig":
        """Config with the sibling's early-stopping / LR-schedule protocol of `window`, then `changes` on top."""
        p = PROTOCOLS[window]
        base = {"patience": p.patience, "plateau_patience": p.plateau_patience, "min_delta": p.min_delta}
        return cls(window=window, **{**base, **changes})

    @property
    def protocol(self) -> WindowProtocol:
        return PROTOCOLS[self.window]

    @property
    def seq_len(self) -> int:
        return self.window

    @property
    def n_features(self) -> int:
        return N_FEATURES

    @property
    def run_id(self) -> str:
        """Run identifier stored in the run files, e.g. `T32-mlp-seed0` (`-check` when windows are capped).

        Not a path: the folder is `run_dir` (`runs/mlp/T32-seed0`); the id keeps the encoder so it stays unique
        across encoders and equal to the ids already written by the TabMlp runs.
        """
        return f"T{self.window}-{self.encoder}-seed{self.seed}" + ("-check" if self.max_windows else "")

    @property
    def run_dir(self) -> Path:
        """Run folder, `<runs_dir>/<encoder>/T<window>-seed<seed>[-check]`."""
        return run_path(self.encoder, self.window, self.seed, self.runs_dir, check=bool(self.max_windows))

    def to_dict(self) -> dict:
        """JSON-ready settings (plus the resolved data protocol, for the record)."""
        d = dataclasses.asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        d["protocol"] = dataclasses.asdict(self.protocol)
        d["protocol"]["attack_splits"] = list(self.protocol.attack_splits)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MAEConfig":
        """Inverse of `to_dict`."""
        d = {k: v for k, v in d.items() if k != "protocol"}
        for k in ("mlp_hidden_dims", "blocks_dims", "threshold_quantiles"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)
