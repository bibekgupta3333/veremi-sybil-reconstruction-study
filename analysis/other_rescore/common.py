"""Shared helpers for the baseline scoring (masked AE, unlabelled ConvAE, supervised ConvAE).

Run every script of this folder from the repo root with `python`. Nothing under `data/` is read or
written; run folders under `src/runs/autoencoders/` are only read.

Contents:
  * `WindowIds`: parses window ids `<receiver_file>#<sender_pseudo>-<sender>#<window index in the link>` into the link
    (track), the crop index, `is_link_start` (crop index 0 = the window's first row is the first message of its link,
    whose log_dtau is missing and stored as 0) and the split key `<group>:<sender>` (group = 0709 / 1416).
  * `InfoLabels`: labels and link indices from the encoder-input `_info.json` files.
  * `RankAuc`: AUROC with integer window weights (cluster bootstrap) and optional strata, computed by one sort; equal
    to sklearn's `roc_auc_score` (ties count one half) and, with strata, to the length-matched definition of
    `docs/protocol.md` (AUROC inside each stratum, weighted by the attack
    windows of the stratum, strata with one class skipped; coverage = share of attack windows in used strata).
  * `ClusterBootstrap`: resampling of sender vehicles with replacement; returns per-window multiplicities.
  * `summarise`: mean and sample sd (ddof 1) over seeds.
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2, 3)
ATTACKS = ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive")
OUT_DIR = Path("analysis/other_rescore")
PARTS_DIR = OUT_DIR / "parts"
INPUT_ROOT = Path("src/data/encoder_input")
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261205


def as_str(ids: np.ndarray) -> np.ndarray:
    """Window ids as a numpy unicode array (score files store bytes or str)."""
    ids = np.asarray(ids)
    if ids.dtype.kind == "S":
        return np.char.decode(ids, "utf-8")
    return ids.astype(str)


@dataclass
class WindowIds:
    """Parsed window ids.

    Attributes:
        ids: (N,) window ids.
        track: (N,) link id (id up to its last `#`).
        crop_index: (N,) index of the window in its link (0 = first crop).
        is_link_start: (N,) bool, crop_index == 0.
        vehicle: (N,) split key `<group>:<sender>`.
    """

    ids: np.ndarray
    track: np.ndarray
    crop_index: np.ndarray
    is_link_start: np.ndarray
    vehicle: np.ndarray

    @classmethod
    def parse(cls, ids: np.ndarray) -> "WindowIds":
        ids = as_str(ids)
        track, crop, vehicle = [], [], []
        for i in ids:
            head, _, tail = i.rpartition("#")
            if not tail.isdigit() or "#" not in head:
                raise ValueError(f"window id without `#<pseudo>-<sender>#<index>`: {i!r}")
            scenario = i.split("/", 1)[0]
            sender = head.rsplit("#", 1)[1].rsplit("-", 1)[1]
            track.append(head)
            crop.append(int(tail))
            vehicle.append(f"{scenario.rsplit('_', 1)[1]}:{sender}")
        crop = np.asarray(crop, dtype=np.int64)
        return cls(ids, np.asarray(track), crop, crop == 0, np.asarray(vehicle))


class InfoLabels:
    """`is_attack`, `attack_code`/`label`, `link_window_index`, `scenario`, `sender` per window id of one input split."""

    def __init__(self, split_dir: str | Path) -> None:
        self.split_dir = Path(split_dir)
        self.rows: dict[str, dict] = {}
        files = sorted(glob.glob(str(self.split_dir / "*" / "*_info.json")))
        if not files:
            raise FileNotFoundError(f"no _info.json under {split_dir}")
        for f in files:
            for w in json.load(open(f))["windows"]:
                self.rows[w["id"]] = {
                    "is_attack": int(w["is_attack"]),
                    "label": int(w.get("attack_code", w.get("label", 0))),
                    "link_window_index": int(w["link_window_index"]),
                    "n_messages": int(w["n_messages"]),
                    "scenario": w["scenario"],
                    "sender": int(w["sender"]),
                }

    def column(self, ids: np.ndarray, key: str) -> np.ndarray:
        """Values of `key` for the given ids (KeyError on an unknown id)."""
        return np.asarray([self.rows[i][key] for i in as_str(ids)])

    def link_labels(self) -> dict[str, int]:
        """`is_attack` per link (track); raises on a link with mixed labels."""
        out: dict[str, int] = {}
        for i, r in self.rows.items():
            k = i.rpartition("#")[0]
            if out.get(k, r["is_attack"]) != r["is_attack"]:
                raise ValueError(f"link with mixed labels: {k}")
            out[k] = r["is_attack"]
        return out


class RankAuc:
    """AUROC of one score vector with fixed labels, for any integer weight vector and optional strata.

    One sort by (stratum, score) at construction; each evaluation is O(N) with `np.bincount`.
    """

    def __init__(self, y: np.ndarray, score: np.ndarray, strata: np.ndarray | None = None) -> None:
        y = np.asarray(y).astype(np.int8)
        score = np.asarray(score, dtype=np.float64)
        if not np.all(np.isfinite(score)):
            raise ValueError("non-finite score")
        strata = np.zeros(len(y), np.int64) if strata is None else np.asarray(strata, np.int64)
        _, strata = np.unique(strata, return_inverse=True)
        order = np.lexsort((score, strata))
        s_sorted, k_sorted = score[order], strata[order]
        new = np.r_[True, (s_sorted[1:] != s_sorted[:-1]) | (k_sorted[1:] != k_sorted[:-1])]
        group_sorted = np.cumsum(new) - 1
        self.n_groups = int(group_sorted[-1]) + 1
        self.group = np.empty(len(y), np.int64)
        self.group[order] = group_sorted
        self.group_stratum = k_sorted[new]
        self.n_strata = int(strata.max()) + 1
        self.y = y
        first = np.r_[True, self.group_stratum[1:] != self.group_stratum[:-1]]
        self._stratum_first_group = np.flatnonzero(first)

    def evaluate(self, weights: np.ndarray | None = None) -> tuple[float, float]:
        """(AUROC, attack coverage). Without strata coverage is 1.0 when both classes are present."""
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, np.float64)
        a = np.bincount(self.group, weights=w * self.y, minlength=self.n_groups)
        b = np.bincount(self.group, weights=w * (1 - self.y), minlength=self.n_groups)
        cb = np.cumsum(b)
        start = np.repeat(cb[self._stratum_first_group] - b[self._stratum_first_group], np.diff(np.r_[self._stratum_first_group, self.n_groups]))
        below = cb - b - start
        num = np.bincount(self.group_stratum, weights=a * (below + 0.5 * b), minlength=self.n_strata)
        a_s = np.bincount(self.group_stratum, weights=a, minlength=self.n_strata)
        b_s = np.bincount(self.group_stratum, weights=b, minlength=self.n_strata)
        ok = (a_s > 0) & (b_s > 0)
        if not ok.any():
            return float("nan"), 0.0
        auc_s = num[ok] / (a_s[ok] * b_s[ok])
        return float(np.average(auc_s, weights=a_s[ok])), float(a_s[ok].sum() / a_s.sum())


class ClusterBootstrap:
    """Resamples clusters (sender vehicles) with replacement; `weights(r)` = per-window multiplicity of replicate r."""

    def __init__(self, cluster: np.ndarray, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> None:
        self.keys, self.index = np.unique(np.asarray(cluster), return_inverse=True)
        self.n_clusters = len(self.keys)
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, self.n_clusters, size=(reps, self.n_clusters))
        self.reps = reps

    def weights(self, r: int) -> np.ndarray:
        counts = np.bincount(self.draws[r], minlength=self.n_clusters)
        return counts[self.index].astype(np.float64)


def ci(values: np.ndarray) -> dict:
    """Percentile 95% interval of bootstrap replicates."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "sd": float(v.std(ddof=1)), "n_reps": int(len(v))}


def summarise(values: list) -> dict:
    """Mean and sample sd (ddof 1) over seeds, plus the per-seed values."""
    a = np.array([v for v in values if v is not None and np.isfinite(v)], float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd": None, "per_seed": values}
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        "per_seed": [None if v is None else float(v) for v in values],
    }


def write_json(path: Path, obj) -> None:
    """JSON with numpy scalars converted."""

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=1))
