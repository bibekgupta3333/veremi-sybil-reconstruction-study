"""Mahalanobis-on-z score of a finished T48 run (the score the sibling unlabelled cells report; adds files only).

Protocol of `autoencoders/autoencoder_t64` (README: "Mahalanobis distance of z to a Gaussian fitted on the z of the fit
windows"): the Gaussian is `autoencoders.encoder.train.Mahalanobis` with the `autoencoders/encoder` ridge (1e-6), fitted on z of the
run's fit windows = the train split minus the validation vehicles that `autoencoders.autoencoder.train` drew with the run's
seed (`vehicle_split(vehicles, val_frac, seed)`), i.e. exactly the windows the model was trained on, both classes,
no label read. Validation p95 / p99 thresholds come from the Mahalanobis scores of the run's validation windows.

Order on the test split: x + mask + ids are read from the data shards only (the `_info.json` files are not opened),
every test window is scored and `test_scores.npz` is written; only then are the labels read from the test
`_info.json` files (ids checked row by row). GridSybil (label 16) = positive; alarm = score >= threshold. Length
alone uses the fixed rule score = -n_messages.

Writes `<run>/mahalanobis_eval/`: `mahalanobis.npz` (mean, precision), `val_scores.npz`, `test_scores.npz`,
`provenance.json`, `metrics.json`. Existing run files are never touched; an existing `metrics.json` stops the run.

Usage (repo root):
    python -m autoencoders.autoencoder.evaluate_mahalanobis --run autoencoders/autoencoder/runs/seed0
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from autoencoders.autoencoder.data import WindowDataset, vehicle_split
from autoencoders.autoencoder.train import environment
from autoencoders.autoencoder.trainer import Trainer
from autoencoders.encoder.train import Mahalanobis

GRIDSYBIL_LABEL = 16
QUANTILES = (0.95, 0.99)
SHORT_LONG_STRATA = (("1-3 rows", 1, 3), (">=4 rows", 4, 48))


@dataclasses.dataclass(frozen=True)
class MahalanobisEvalConfig:
    """Settings of one Mahalanobis evaluation.

    Attributes:
        run_dir: finished run folder of `autoencoders.autoencoder.train` (best.pt, config.json, summary.json).
        ridge: added to the z covariance diagonal before inversion (the `autoencoders/encoder` / `autoencoders/autoencoder_t64`
            value).
        device: torch device for scoring.
        workers: processes that decode the JSON shards.
        out_name: sub-folder of the run folder that receives every output.
    """

    run_dir: str
    ridge: float = 1e-6
    device: str = "cpu"
    workers: int = 8
    out_name: str = "mahalanobis_eval"


def _read_data_shard(path: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """One data shard (no info file) -> x (W, T, F) float32 with padding rows zeroed, mask (W, T) bool, ids."""
    windows = json.loads(Path(path).read_text())["windows"]
    x = np.asarray([w["x"] for w in windows], dtype=np.float32)
    mask = np.asarray([w["mask"] for w in windows], dtype=bool)
    x[~mask] = 0.0
    return x, mask, [w["id"] for w in windows]


class LabelBlindSplit:
    """A split read from its data shards only; the labels come later, from the info files, on request.

    Attributes:
        data_dir: encoder input folder.
        split: split name.
        x, mask, ids, n_messages: the windows, in sorted shard order (the order of `WindowDataset.load`).
        label_reads: how many times the labels were read.
    """

    def __init__(self, data_dir: str | Path, split: str, workers: int) -> None:
        self.data_dir, self.split, self.label_reads = Path(data_dir), split, 0
        self.paths = sorted((self.data_dir / split).glob("b*/part-?????.json"))
        if not self.paths:
            raise FileNotFoundError(f"no shards for split {split!r} under {data_dir}")
        with ProcessPoolExecutor(min(workers, len(self.paths)), mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_read_data_shard, [str(p) for p in self.paths]))
        self.x = np.concatenate([p[0] for p in parts])
        self.mask = np.concatenate([p[1] for p in parts])
        self.ids = np.asarray(sum((p[2] for p in parts), []))
        self.n_messages = self.mask.sum(axis=1).astype(np.int32)

    def labels(self) -> np.ndarray:
        """(N,) label codes from the `_info.json` files, checked id by id against the data shards."""
        self.label_reads += 1
        ids, labels, n = [], [], []
        for p in self.paths:
            rows = json.loads(p.with_name(p.stem + "_info.json").read_text())["windows"]
            ids += [r["id"] for r in rows]
            labels += [int(r["label"]) for r in rows]
            n += [int(r["n_messages"]) for r in rows]
        if not np.array_equal(np.asarray(ids), self.ids):
            raise ValueError(f"{self.split}: info ids differ from the data shard ids")
        if not np.array_equal(np.asarray(n, dtype=np.int32), self.n_messages):
            raise ValueError(f"{self.split}: info n_messages differ from the mask row counts")
        return np.asarray(labels, dtype=np.int64)


class Metrics:
    """Window metrics with GridSybil as the positive class (the `autoencoders/autoencoder_t64` definitions)."""

    @staticmethod
    def at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
        """Precision / recall / F1 / benign FPR + confusion for `score >= threshold` = alarm."""
        pred = scores >= threshold
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "benign_fpr": fp / (fp + tn) if fp + tn else 0.0,
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    @classmethod
    def full(cls, y: np.ndarray, scores: np.ndarray, thresholds: dict[str, float] | None = None) -> dict:
        """AUROC, PR-AUC and the metrics at each named threshold."""
        out = {"auroc": float(roc_auc_score(y, scores)), "pr_auc": float(average_precision_score(y, scores))}
        if thresholds:
            out["thresholds"] = {f"val_{q}": cls.at_threshold(y, scores, t) for q, t in thresholds.items()}
        return out


class MahalanobisEvaluation:
    """Fits the Gaussian on the fit-window z of one run, scores val and test, then reads the test labels.

    Attributes:
        settings: evaluation settings.
        run_dir: the run folder.
        out_dir: the output folder (inside the run folder).
        trainer: the run's best checkpoint.
    """

    def __init__(self, settings: MahalanobisEvalConfig) -> None:
        self.settings = settings
        self.run_dir = Path(settings.run_dir)
        self.out_dir = self.run_dir / settings.out_name
        self.summary = json.loads((self.run_dir / "summary.json").read_text())
        self.trainer = Trainer.from_checkpoint(self.run_dir / "best.pt", settings.device)
        self.run_settings = self.trainer.settings
        on_disk = json.loads((self.run_dir / "config.json").read_text())
        stored = torch.load(self.run_dir / "best.pt", map_location="cpu", weights_only=False)["config"]
        if on_disk != stored:
            raise ValueError("best.pt config differs from config.json")
        self.defaulted_keys = sorted(set(self.run_settings.to_dict()) - set(stored))

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def fit_and_val(self) -> tuple[Mahalanobis, dict, dict]:
        """Rebuilds the run's fit / val windows, fits the Gaussian on fit z, returns it + val thresholds + facts."""
        s = self.run_settings
        if s.val_frac <= 0:
            raise ValueError("this run used an on-disk val split; only in-code vehicle splits are supported")
        train = WindowDataset.load(s.data_dir, "train", workers=self.settings.workers)
        fit_rows, val_rows = vehicle_split(train.vehicles, s.val_frac, s.seed)
        fit, val = train.take(fit_rows), train.take(val_rows)
        if len(fit) != self.summary["fit_windows"] or len(val) != self.summary["val_windows"]:
            raise ValueError(
                f"rebuilt fit / val {len(fit)} / {len(val)} differ from the run's "
                f"{self.summary['fit_windows']} / {self.summary['val_windows']}"
            )
        if set(fit.vehicles) & set(val.vehicles):
            raise ValueError("a sender vehicle is in both fit and val")
        fit_z = self.trainer.score(fit.x, fit.mask)["z"]
        maha = Mahalanobis(self.settings.ridge).fit(fit_z)
        cov = np.cov(fit_z.astype(np.float64), rowvar=False) + self.settings.ridge * np.eye(fit_z.shape[1])
        val_out = self.trainer.score(val.x, val.mask)
        val_maha = maha.score(val_out["z"]).astype(np.float32)
        val_pooled = float(
            (val_out["error"].astype(np.float64) * val.n_messages).sum() / val.n_messages.sum()
        )  # pooled masked MSE over real rows (= the run's best_val_loss)
        np.savez(self.out_dir / "mahalanobis.npz", mean=maha.mean, precision=maha.precision)
        np.savez(
            self.out_dir / "val_scores.npz",
            ids=val.ids.astype(str),
            n_messages=val.n_messages,
            mahalanobis=val_maha,
            recon_error=val_out["error"].astype(np.float32),
        )
        thresholds = {f"p{round(q * 100):d}": float(np.quantile(val_maha, q)) for q in QUANTILES}
        facts = {
            "train_windows": len(train),
            "fit_windows": len(fit),
            "fit_vehicles": len(set(fit.vehicles)),
            "val_windows": len(val),
            "val_vehicles": len(set(val.vehicles)),
            "covariance_condition_number": float(np.linalg.cond(cov)),
            "val_pooled_masked_mse_recomputed": val_pooled,
            "val_pooled_masked_mse_run": self.summary["best_val_loss"],
            "val_mahalanobis_thresholds": thresholds,
        }
        return maha, thresholds, facts

    def run(self) -> dict:
        """Writes every output file and returns the metrics."""
        if (self.out_dir / "metrics.json").exists():
            raise FileExistsError(f"{self.out_dir / 'metrics.json'} exists; outputs are never overwritten")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        maha, thresholds, facts = self.fit_and_val()
        test = LabelBlindSplit(self.run_settings.data_dir, "test", self.settings.workers)
        out = self.trainer.score(test.x, test.mask)
        test_maha = maha.score(out["z"]).astype(np.float32)
        np.savez(
            self.out_dir / "test_scores.npz",
            ids=test.ids.astype(str),
            n_messages=test.n_messages,
            mahalanobis=test_maha,
            recon_error=out["error"].astype(np.float32),
            z=out["z"].astype(np.float32),
        )
        provenance = {
            "run": str(self.run_dir),
            "seed": self.run_settings.seed,
            "split_rule": "vehicle_split(train vehicles, val_frac, seed) of autoencoders.autoencoder.data (as in training)",
            "val_frac": self.run_settings.val_frac,
            "data_dir": self.run_settings.data_dir,
            "config_keys_filled_from_defaults": self.defaulted_keys,
            "checkpoint": {
                "path": str(self.run_dir / "best.pt"),
                "sha256": self._sha256(self.run_dir / "best.pt"),
                "epoch": self.summary["best_epoch"],
            },
            "mahalanobis": {
                "class": "autoencoders.encoder.train.Mahalanobis",
                "ridge": self.settings.ridge,
                "fitted_on": "z of the fit windows (train minus the run's validation vehicles), both classes, "
                "no label read",
                "thresholds_from": "Mahalanobis scores of the run's validation windows (p95 / p99), no label read",
            },
            **facts,
            "test_windows": len(test.ids),
            "test_labels_read_before_scores_saved": test.label_reads > 0,
            "config": dataclasses.asdict(self.settings),
            "environment": environment(self.trainer.device),
        }
        (self.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))

        codes = test.labels()
        if set(np.unique(codes)) - {0, GRIDSYBIL_LABEL}:
            raise ValueError(f"unexpected test labels {sorted(set(np.unique(codes)))}")
        y = (codes == GRIDSYBIL_LABEL).astype(np.int64)
        n = test.n_messages.astype(np.int64)
        length = -n.astype(np.float64)
        strata = {}
        for name, lo, hi in SHORT_LONG_STRATA:
            sel = (n >= lo) & (n <= hi)
            strata[name] = {
                "windows": int(sel.sum()),
                "gridsybil": int(y[sel].sum()),
                "auroc_mahalanobis": float(roc_auc_score(y[sel], test_maha[sel])),
                "auroc_length_minus_n": float(roc_auc_score(y[sel], length[sel])),
            }
        metrics = {
            "run": self.run_dir.name,
            "seed": self.run_settings.seed,
            "note": "GridSybil = positive; alarm = score >= threshold; labels read after test_scores.npz was written",
            "test": {"windows": int(len(y)), "benign": int((y == 0).sum()), "gridsybil": int(y.sum())},
            "fit_windows": facts["fit_windows"],
            "window": {
                "mahalanobis": Metrics.full(y, test_maha.astype(np.float64), thresholds),
                "reconstruction_recheck": Metrics.full(y, out["error"].astype(np.float64)),
            },
            "length_only": {
                "rule": "score = -n_messages (shorter = more anomalous), fixed before reading labels",
                **Metrics.full(y, length),
            },
            "strata_short_long": strata,
            "seconds": round(time.time() - t0, 1),
        }
        (self.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="run folder, e.g. autoencoders/autoencoder/runs/seed0")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    result = MahalanobisEvaluation(MahalanobisEvalConfig(a.run, device=a.device, workers=a.workers)).run()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
