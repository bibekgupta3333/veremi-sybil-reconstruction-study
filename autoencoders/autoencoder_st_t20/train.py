"""Trains the supervised T = 20 autoencoder (classifier head on z) on the benign + GridSybil train windows.

Data: `src/data/encoder_input/all/T20_benign_grid/` (benign of all 8 scenario folders + GridSybil attack windows of the
2 GridSybil folders; no overlap; train / val / test = 85 / 7.5 / 7.5 by vehicle key `<group>:<vehicle>`, fixed on
disk, the all/T32_benign_grid split). Inputs are `x` and `mask` only; the target is `is_attack` (Benign 0,
GridSybil 1). The BCE class weight comes from the train counts. The val split drives the LR schedule, early stopping,
best-checkpoint selection and the two alarm thresholds (max F1 on val; benign FPR 5% on val). The test split is never
read here. The protocol and every setting are `autoencoders.autoencoder_st_t32.train`'s; only the window length and the model
depth (`n_down`) differ.

Writes `autoencoders/autoencoder_st_t20/runs/<run_id>/`: config.json, env.json, history.jsonl, train.log, curves.png, best.pt,
last.pt, summary.json. `Experiment`, `parse_args` and `main` are shared with the T = 10 / 5 packages (class attributes
select the package).

Usage (repo root):
    python -m autoencoders.autoencoder_st_t20.train --seed 0
    python -m autoencoders.autoencoder_st_t20.train --seed 0 --log-feature-error
    python -m autoencoders.autoencoder_st_t20.train --seed 0 --resume
    python -m autoencoders.autoencoder_st_t20.train --seed 1 --epochs 2 --max-shards 1 --device cpu
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from autoencoders.autoencoder_st_t20.config import N_DOWN, N_FEATURES, SEQ_LEN, TOTAL_PARAMS, SupervisedAEConfig
from autoencoders.autoencoder_st_t20.data import WindowDataset
from autoencoders.autoencoder_st_t20.metrics import TrackScores, val_thresholds
from autoencoders.autoencoder_st_t20.model import SupervisedAutoencoder, count_params
from autoencoders.autoencoder_st_t20.trainer import RunLog, Trainer, pick_device, seed_everything
from autoencoders.autoencoder_st_t32.train import environment

TRAIN_SPLIT, VAL_SPLIT = "train", "val"  # the only splits this script reads; test stays for the notebook


class Experiment:
    """One run: load train and val, check labels and splits, fit, set val thresholds, write the run folder.

    Class attributes (overridden by the T = 10 / 5 packages): config_cls, trainer_cls, default_shape
    ((seq_len, n_down, n_features, latent_dim, head_hidden) of the package's model) and total_params (asserted for
    that shape).
    """

    config_cls = SupervisedAEConfig
    trainer_cls = Trainer
    default_shape = (SEQ_LEN, N_DOWN, N_FEATURES, 16, 32)
    total_params = TOTAL_PARAMS

    def __init__(self, settings: SupervisedAEConfig, max_shards: int = 0, resume: bool = False) -> None:
        self.settings = settings
        self.max_shards = max_shards
        self.resume = resume
        self.run_dir = Path(settings.runs_dir) / settings.run_id

    def run(self) -> dict:
        s = self.settings
        if (self.run_dir / "summary.json").exists():
            raise FileExistsError(f"{self.run_dir} already holds a finished run; remove it or pick another seed")
        if self.resume:
            if not (self.run_dir / "last.pt").exists():
                raise FileNotFoundError(f"--resume: no last.pt in {self.run_dir}")
            saved = self.config_cls.from_dict(json.loads((self.run_dir / "config.json").read_text()))
            if dataclasses.replace(saved, device=s.device, workers=s.workers, cache_dir=s.cache_dir) != s:
                raise ValueError("--resume: settings differ from the run's config.json")
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            for name in ("history.jsonl", "train.log", "best.pt", "last.pt"):
                (self.run_dir / name).unlink(missing_ok=True)
        log = RunLog(self.run_dir / "train.log")
        seed_everything(s.seed)
        device = pick_device(s.device)
        (self.run_dir / "config.json").write_text(json.dumps(s.to_dict(), indent=2))
        (self.run_dir / "env.json").write_text(json.dumps(environment(device), indent=2))

        t0 = time.time()
        load = dict(workers=s.workers, max_shards=self.max_shards, cache_dir=s.cache_dir)
        train = WindowDataset.load(s.data_dir, TRAIN_SPLIT, **load)
        val = WindowDataset.load(s.data_dir, VAL_SPLIT, **load)
        counts = self.check_inputs(train, val, log, s.seq_len)
        pos_weight = counts["train"]["benign"] / counts["train"]["gridsybil"]
        train_tracks, val_tracks = TrackScores(train.tracks), TrackScores(val.tracks)
        log(
            f"train {len(train):,} / val {len(val):,} windows ({time.time() - t0:.0f}s to load), "
            f"shape {train.x.shape[1:]} + mask; vehicles {len(set(train.vehicles)):,} / {len(set(val.vehicles)):,}; "
            f"tracks {len(train_tracks):,} / {len(val_tracks):,}; classes {json.dumps(counts)}; "
            f"pos_weight = n_benign / n_gridsybil (train) = {pos_weight:.4f}"
        )
        log(f"padding share train {1 - train.mask.mean():.3f} / val {1 - val.mask.mean():.3f}")
        by_family = {d.split: self.family_counts(d) for d in (train, val)}
        log(f"windows per family x class: {json.dumps(by_family)}")
        model = SupervisedAutoencoder(s)
        params = count_params(model)
        shape = (s.seq_len, s.n_down, s.n_features, s.latent_dim, s.head_hidden)
        if shape == self.default_shape and params != self.total_params:
            raise AssertionError(f"expected {self.total_params:,} parameters, got {params:,}")
        log(
            f"SupervisedAutoencoder: {params:,} trainable parameters (autoencoder {count_params(model.autoencoder):,}"
            f" + head {count_params(model.head):,}), input 14 x {s.seq_len}, {s.n_down} stride-2 stages "
            f"(latent length {model.autoencoder.short_len}), z {s.latent_dim}"
        )
        trainer = self.trainer_cls(model, s, device, pos_weight)
        result = trainer.fit((train.x, train.mask, train.y), (val.x, val.mask, val.y), self.run_dir, self.resume)
        thresholds = self.fit_thresholds(trainer, val, val_tracks, log)
        summary = {
            "run_id": s.run_id,
            "params": params,
            **result,
            "train_windows": len(train),
            "val_windows": len(val),
            "train_tracks": len(train_tracks),
            "val_tracks": len(val_tracks),
            "class_counts": counts,
            "family_counts": by_family,
            "pos_weight": pos_weight,
            **thresholds,
            "wall_seconds": round(time.time() - t0, 1),
            "device": str(device),
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        log(f"done: {json.dumps(summary)}")
        return summary

    @staticmethod
    def family_counts(data: WindowDataset) -> dict[str, dict[str, int]]:
        """{family: {"benign": n, "gridsybil": n}} windows of one split."""
        out: dict[str, dict[str, int]] = {}
        for family in sorted(set(data.info["family"].tolist())):
            rows = data.info["family"] == family
            out[family] = {"benign": int((data.y[rows] == 0).sum()), "gridsybil": int((data.y[rows] == 1).sum())}
        return out

    @staticmethod
    def check_inputs(train: WindowDataset, val: WindowDataset, log: RunLog, seq_len: int) -> dict:
        """Windows of the configured length, labels 0 / 1 with both classes, no sender vehicle in both splits, one
        label per track."""
        for data in (train, val):
            if data.x.shape[1] != seq_len:
                raise ValueError(f"{data.split}: windows have {data.x.shape[1]} rows, the config says {seq_len}")
        counts = {"train": train.check_labels(), "val": val.check_labels()}
        shared = set(train.vehicles) & set(val.vehicles)
        if shared:
            raise ValueError(f"{len(shared)} sender vehicles are in both train and val")
        for data in (train, val):
            _, mixed = TrackScores(data.tracks).track_labels(data.y)
            if mixed:
                raise ValueError(f"{data.split}: {mixed} tracks hold windows with different labels")
        log(
            "checks: labels 0 / 1 with both classes in train and val, label names agree, GridSybil only from the "
            "GridSybil folders; no shared vehicle key; one label per track"
        )
        return counts

    def fit_thresholds(self, trainer: Trainer, val: WindowDataset, val_tracks: TrackScores, log: RunLog) -> dict:
        """Alarm thresholds of the best model from the val split only: per window and per track (max / mean)."""
        prob = trainer.predict(val.x, val.mask)["prob"]
        window = val_thresholds(val.y, prob, self.settings.target_fpr)
        track_y, _ = val_tracks.track_labels(val.y)
        track = {
            how: val_thresholds(track_y, agg, self.settings.target_fpr)
            for how, agg in val_tracks.aggregate(prob).items()
        }
        log(f"val thresholds (window): {json.dumps(window)}")
        return {"thresholds": {"window": window, "track": track}, "threshold_source": "val split"}


def parse_args(
    argv: list[str] | None = None, config_cls: type = SupervisedAEConfig, description: str = ""
) -> tuple[SupervisedAEConfig, int, bool]:
    p = argparse.ArgumentParser(description=description or __doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None, help="max epochs (default from the config)")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true", help="continue the run from its last.pt")
    p.add_argument("--recon-weight", type=float, default=None, help="lambda of the reconstruction loss")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--cache-dir", default=None, help='decoded-shard cache ("" disables it)')
    p.add_argument("--workers", type=int, default=None, help="shard-decoding processes")
    p.add_argument("--max-shards", type=int, default=0, help="read only the first N shards per split (quick checks)")
    p.add_argument(
        "--log-feature-error", action="store_true", help="write feature_history.jsonl (run id seed<k>_featlog)"
    )
    a = p.parse_args(argv)
    changes = {"seed": a.seed, "device": a.device, "log_feature_error": a.log_feature_error}
    for key, value in (
        ("max_epochs", a.epochs),
        ("recon_weight", a.recon_weight),
        ("data_dir", a.data_dir),
        ("runs_dir", a.runs_dir),
        ("cache_dir", a.cache_dir),
        ("workers", a.workers),
    ):
        if value is not None:
            changes[key] = value
    return dataclasses.replace(config_cls(), **changes), a.max_shards, a.resume


def main(argv: list[str] | None = None, experiment_cls: type = Experiment, description: str = "") -> None:
    settings, max_shards, resume = parse_args(argv, experiment_cls.config_cls, description)
    experiment_cls(settings, max_shards, resume).run()


if __name__ == "__main__":
    main()
