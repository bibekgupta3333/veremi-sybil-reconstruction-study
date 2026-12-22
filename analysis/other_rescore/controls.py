"""Saved ConvAE score and label readers for grouped comparisons."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ATTACKS,
    INPUT_ROOT,
    PARTS_DIR,
    SEEDS,
    ClusterBootstrap,
    InfoLabels,
    RankAuc,
    WindowIds,
    as_str,
    ci,
    summarise,
    write_json,
)

MAE_TS = (64, 48, 32, 20, 10, 5)
UNL_TS = (64, 48, 32, 20, 10, 5)
MAE_SCORES = ("masked_recon", "full_recon", "mahalanobis")
TOL = 1e-9


class Labels:
    """Lazily loaded label sources."""

    def __init__(self) -> None:
        self._t64 = self._t48 = self._link32 = None

    @property
    def t64(self) -> InfoLabels:
        if self._t64 is None:
            self._t64 = InfoLabels(INPUT_ROOT / "benign_gridsybil/T64/test")
        return self._t64

    @property
    def t48(self) -> InfoLabels:
        if self._t48 is None:
            self._t48 = InfoLabels(INPUT_ROOT / "benign_gridsybil/T48/test")
        return self._t48

    @property
    def link32(self) -> dict[str, int]:
        if self._link32 is None:
            self._link32 = InfoLabels(INPUT_ROOT / "all/T32_benign_grid/test").link_labels()
        return self._link32


LABELS = Labels()


class ParsedIdCache:
    """Parsed ids keyed by (input, part); re-use is allowed only when the id array is byte-identical (sha1)."""

    def __init__(self) -> None:
        self.store: dict = {}
        self.reuses = 0

    def get(self, key, ids: np.ndarray) -> "SlimIds":
        ids = as_str(ids)
        digest = hashlib.sha1(ids.tobytes()).hexdigest() + str(ids.dtype)
        hit = self.store.get(key)
        if hit is not None and hit.digest == digest:
            self.reuses += 1
            return hit
        w = WindowIds.parse(ids)
        slim = SlimIds(digest, w.is_link_start, w.vehicle, w.crop_index)
        self.store[key] = slim
        return slim


class SlimIds:
    """What the analysis keeps of the parsed ids (the id strings themselves are dropped to save memory)."""

    def __init__(self, digest: str, is_link_start: np.ndarray, vehicle: np.ndarray, crop_index: np.ndarray) -> None:
        self.digest, self.is_link_start, self.vehicle, self.crop_index = digest, is_link_start, vehicle, crop_index

    @staticmethod
    def concat(a: "SlimIds", b: "SlimIds") -> "SlimIds":
        return SlimIds(a.digest + "+" + b.digest, np.r_[a.is_link_start, b.is_link_start], np.r_[a.vehicle, b.vehicle], np.r_[a.crop_index, b.crop_index])


IDS = ParsedIdCache()


class Pair:
    """Benign-test + attack-test windows of one run and one attack: parsed ids, labels, n_messages, scores, thresholds."""

    def __init__(self, w: SlimIds, y, n, scores: dict, thresholds: dict, val_scores: dict | None = None) -> None:
        self.w = w
        self.y = np.asarray(y).astype(int)
        self.n = np.asarray(n).astype(int)
        self.scores = scores
        self.thresholds = thresholds
        self.val_scores = val_scores or {}
        if not ((self.y == 0).any() and (self.y == 1).any()):
            raise ValueError("one class only")

    def strata_len(self) -> np.ndarray:
        return self.n

    def strata_len_start(self) -> np.ndarray:
        return self.n * 2 + self.w.is_link_start.astype(int)


class MaskedAeRun:
    """One masked-AE run folder."""

    def __init__(self, enc: str, t: int, seed: int) -> None:
        self.dir = Path(f"src/runs/autoencoders/masked_autoencoder/runs/{enc}/T{t}-seed{seed}")
        self.t = t
        self.summary = json.load(open(self.dir / "summary.json"))
        self.stored = json.load(open(self.dir / "test_metrics.json"))["attacks"]
        self.benign = np.load(self.dir / "scores" / "test.npz")
        self.val = np.load(self.dir / "scores" / "val.npz")

    def attacks(self) -> list[str]:
        return list(self.stored)

    def pair(self, attack: str) -> Pair:
        b = self.benign
        th = self.summary["thresholds"]["window"]
        vs = {k: self.val[k] for k in MAE_SCORES}
        wb = IDS.get((f"mae_T{self.t}", "test"), b["ids"])
        if self.t == 64:
            y = LABELS.t64.column(as_str(b["ids"]), "is_attack")
            return Pair(wb, y, b["n_messages"], {k: b[k].astype(np.float64) for k in MAE_SCORES}, th, vs)
        a = np.load(self.dir / "scores" / f"test_{attack.lower()}.npz")
        wa = IDS.get((f"mae_T{self.t}", attack), a["ids"])
        y = np.r_[np.zeros(len(b["ids"]), int), np.ones(len(a["ids"]), int)]
        n = np.r_[b["n_messages"], a["n_messages"]]
        return Pair(SlimIds.concat(wb, wa), y, n, {k: np.r_[b[k], a[k]].astype(np.float64) for k in MAE_SCORES}, th, vs)


class UnlabelledRun:
    """One unlabelled ConvAE run (GridSybil vs benign only); scores 'recon' and 'mahalanobis'."""

    def __init__(self, t: int, seed: int) -> None:
        self.t, self.seed = t, seed
        if t == 64:
            d = Path(f"src/runs/autoencoders/autoencoder_t64/runs/seed{seed}")
            self.dir = d
            load = lambda split, k: np.load(d / f"{split}_{k}.npy", allow_pickle=True)  # noqa: E731
            keys = {"recon": "recon_error", "mahalanobis": "mahalanobis"}
            self.th = json.load(open(d / "summary.json"))["thresholds"]["window"]
            self.th = {"recon": self.th["reconstruction"], "mahalanobis": self.th["mahalanobis"]}
            self.threshold_source = f"{d}/summary.json thresholds.window (val = in-code VehicleSplit draw, mixed)"
        elif t == 48:
            d = Path(f"src/runs/autoencoders/autoencoder/runs/seed{seed}/mahalanobis_eval")
            self.dir = d
            te, va = np.load(d / "test_scores.npz"), np.load(d / "val_scores.npz")
            src = {"test": te, "val": va}
            load = lambda split, k: src[split][k]  # noqa: E731
            keys = {"recon": "recon_error", "mahalanobis": "mahalanobis", "ids": "ids", "n_messages": "n_messages"}
            m = json.load(open(d / "metrics.json"))["window"]["mahalanobis"]["thresholds"]
            self.th = {
                "recon": {q: float(np.quantile(va["recon_error"], p)) for q, p in (("p95", 0.95), ("p99", 0.99))},
                "mahalanobis": {"p95": m["val_p95"]["threshold"], "p99": m["val_p99"]["threshold"]},
            }
            self.threshold_source = (
                f"{d}: package src/runs/autoencoders/autoencoder stores no thresholds; recon = np.quantile of val_scores.npz recon_error "
                "(computed here, rule of the other unlabelled packages), Mahalanobis = metrics.json val_p95 / val_p99"
            )
        else:
            d = Path(f"src/runs/autoencoders/autoencoder_t{t}/runs/seed{seed}")
            self.dir = d
            load = lambda split, k: np.load(d / "scores" / f"{split}_{k}.npy", allow_pickle=True)  # noqa: E731
            keys = {"recon": "reconstruction", "mahalanobis": "mahalanobis"}
            th = json.load(open(d / "summary.json"))["thresholds"]["window"]
            self.th = {"recon": th["reconstruction"], "mahalanobis": th["mahalanobis"]}
            self.threshold_source = f"{d}/summary.json thresholds.window (mixed val, unlabelled)"
        self.ids = as_str(load("test", keys.get("ids", "ids")))
        self.n = load("test", keys.get("n_messages", "n_messages"))
        self.scores = {k: load("test", v).astype(np.float64) for k, v in keys.items() if k in ("recon", "mahalanobis")}
        self.val_scores = {k: load("val", v).astype(np.float64) for k, v in keys.items() if k in ("recon", "mahalanobis")}

    def labels(self) -> np.ndarray:
        if self.t == 64:
            return LABELS.t64.column(self.ids, "is_attack")
        if self.t == 48:
            return LABELS.t48.column(self.ids, "is_attack")
        link = LABELS.link32
        return np.asarray([link[i.rpartition("#")[0]] for i in self.ids])

    def pair(self) -> Pair:
        return Pair(IDS.get((f"unl_T{self.t}", "test"), self.ids), self.labels(), self.n, self.scores, self.th, self.val_scores)
