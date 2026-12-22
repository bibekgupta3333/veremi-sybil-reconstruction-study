"""Reader for the one-class encoder inputs `src/data/encoder_input/all/T<T>_benign/` with an npz cache.

Only the window shards (`part-*.json`: id, x, mask) are read here, never the `_info.json` files that hold the labels.
Arrays are cached as `.npz` under `src/data/cache/simple_baselines/T<T>/`.
"""

from __future__ import annotations

import glob
import gzip
import json
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
INPUT_ROOT = REPO / "src" / "data" / "encoder_input" / "all"
CACHE_ROOT = REPO / "src" / "data" / "cache" / "simple_baselines"
PROTECTED = (REPO / "src" / "data" / "VeReMi-Dataset").resolve()
EVAL_SPLITS = (
    "val",
    "test",
    "test_gridsybil",
    "test_datareplay",
    "test_dosrandom",
    "test_dosdisruptive",
)
FEATURES = (
    "claimed_pos_x",
    "claimed_pos_y",
    "rx_pos_x",
    "rx_pos_y",
    "claimed_vel_x",
    "claimed_vel_y",
    "rx_vel_x",
    "rx_vel_y",
    "claimed_acl_x",
    "claimed_acl_y",
    "range",
    "bearing",
    "log_dtau",
)


def safe_dir(path: Path) -> Path:
    """Creates `path`, refusing anything under the raw trace directory."""
    real = path.resolve()
    if real == PROTECTED or PROTECTED in real.parents:
        raise PermissionError(f"refusing to write under data/: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class WindowSplit:
    """Windows of one split.

    Attributes:
        ids: (N,) window ids `<receiver_file>#<sender_pseudo>-<sender>#<crop index>`.
        x: (N, T, 13) float32 normalised features, padding rows zero.
        mask: (N, T) bool, True for real rows (prefix mask).
    """

    ids: np.ndarray
    x: np.ndarray
    mask: np.ndarray

    @property
    def n(self) -> np.ndarray:
        """(N,) number of real rows (= n_messages)."""
        return self.mask.sum(axis=1).astype(np.int64)

    def __len__(self) -> int:
        return len(self.ids)


def _read_shard(path: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as handle:
        windows = json.load(handle)["windows"]
    ids = [w["id"] for w in windows]
    x = np.asarray([w["x"] for w in windows], dtype=np.float32)
    mask = np.asarray([w["mask"] for w in windows], dtype=bool)
    return ids, x, mask


class WindowStore:
    """Loads splits of `all/T<T>_benign` (shard order = sorted file names, window order inside a shard)."""

    def __init__(self, window: int, workers: int = 8) -> None:
        self.window = window
        self.input_dir = INPUT_ROOT / f"T{window}_benign"
        self.cache_dir = CACHE_ROOT / f"T{window}"
        self.workers = workers
        self.metadata = json.load(open(self.input_dir / "metadata.json"))
        if tuple(self.metadata["features"]) != FEATURES:
            raise ValueError(f"unexpected feature order in {self.input_dir}")
        norm = self.metadata["normalisation"]
        self.mean = np.asarray(norm["mean"], np.float64)
        self.std = np.asarray(norm["std"], np.float64)

    def shards(self, split: str) -> list[str]:
        files = sorted(
            p
            for ext in (".json", ".json.gz")
            for p in glob.glob(str(self.input_dir / split / "b*" / ("part-*" + ext)))
            if not p.endswith("_info" + ext)
        )
        if not files:
            raise FileNotFoundError(f"no shards for {split} under {self.input_dir}")
        return files

    def load(self, split: str) -> WindowSplit:
        cache = self.cache_dir / f"{split}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            return WindowSplit(z["ids"], z["x"], z["mask"])
        files = self.shards(split)
        with Pool(self.workers) as pool:
            parts = pool.map(_read_shard, files)
        ids = np.asarray([i for p in parts for i in p[0]])
        x = np.concatenate([p[1] for p in parts])
        mask = np.concatenate([p[2] for p in parts])
        if x.shape[1:] != (self.window, len(FEATURES)):
            raise ValueError(f"{split}: x shape {x.shape}")
        if not np.all(mask[:, :1]) or np.any(np.diff(mask.astype(np.int8), axis=1) > 0):
            raise ValueError(f"{split}: mask is not a non-empty prefix mask")
        if np.any(x[~mask] != 0):
            raise ValueError(f"{split}: non-zero padding rows")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError(f"{split}: duplicate window ids")
        safe_dir(self.cache_dir)
        np.savez(cache, ids=ids, x=x, mask=mask)
        return WindowSplit(ids, x, mask)


def denormalise(store: WindowStore, x: np.ndarray, column: int) -> np.ndarray:
    """Feature `column` of `x` in physical units."""
    return x[..., column].astype(np.float64) * store.std[column] + store.mean[column]


if __name__ == "__main__":
    import sys

    for t in map(int, sys.argv[1:] or ["32", "5"]):
        s = WindowStore(t)
        for split in ("train",) + EVAL_SPLITS:
            w = s.load(split)
            print(f"T{t} {split}: {len(w)} windows", flush=True)
