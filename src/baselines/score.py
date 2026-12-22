"""Label-free window scores of the simple baselines on the one-class inputs all/T32_benign and all/T5_benign.

Scores (higher = more anomalous), all fitted on benign train only, nothing fitted on val or test:

* `residual_max`, `residual_mean`: kinematic consistency. For consecutive real rows i-1, i of a window with
  0 < Δt_i <= 1.5 s (Δt_i = exp(log_dtau_i), the receive-time gap to the previous message of the same link),
  r_i = || p_i - p_{i-1} - v_{i-1} Δt_i || in metres (p = claimed position, v = claimed velocity, de-normalised with the
  input's train mean / std); the definition of `audit/ghost_audit.LinkCoherence`. Window score = max / mean over its
  valid pairs. Fill rule: a window with no valid pair (1 real row, or every gap > 1.5 s) scores 0 (= no evidence, the
  lowest possible score). No fitting.
* `knn5`: mean Euclidean distance to the 5 nearest benign-train windows, features = the flattened normalised window
  x (T x 13) with padding rows zero (no mask vector, no length feature); reference = 100,000 benign train windows drawn
  with numpy default_rng(0) without replacement (all train windows if fewer). Brute force: float32 candidates on torch, float64 re-ranking.
* `iforest`: sklearn IsolationForest(n_estimators=200, max_samples=256, random_state=0) on the same features and the
  same 100,000-window subsample; score = -score_samples.

Writes `scores/T<T>/<split>.npz` (ids, n, scores, n_pairs) for val, test and the four attack test splits, before any
label is read, plus `scores/score_provenance.json`.

Run from the repo root:
    python src/baselines/score.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from windows import EVAL_SPLITS, WindowSplit, WindowStore, denormalise, safe_dir  # noqa: E402

WINDOWS = (32, 5)
SCORES_DIR = HERE.parents[1] / "src/runs/baselines/simple_baselines/scores"
REF_SIZE = 100_000
REF_SEED = 0
K = 5
MAX_GAP_S = 1.5
IFOREST = {"n_estimators": 200, "max_samples": 256, "random_state": 0}


class KinematicResidual:
    """Constant-velocity position residual between consecutive real rows of a window."""

    def __init__(self, store: WindowStore, max_gap_s: float = MAX_GAP_S) -> None:
        self.store = store
        self.max_gap_s = max_gap_s

    def pairs(self, w: WindowSplit) -> tuple[np.ndarray, np.ndarray]:
        """(N, T-1) residual in metres and (N, T-1) bool validity of each consecutive pair."""
        px, py = denormalise(self.store, w.x, 0), denormalise(self.store, w.x, 1)
        vx, vy = denormalise(self.store, w.x, 4), denormalise(self.store, w.x, 5)
        dt = np.exp(denormalise(self.store, w.x, 12))
        dt_i = dt[:, 1:]
        valid = w.mask[:, 1:] & w.mask[:, :-1] & (dt_i > 0) & (dt_i <= self.max_gap_s)
        rx = px[:, 1:] - px[:, :-1] - vx[:, :-1] * dt_i
        ry = py[:, 1:] - py[:, :-1] - vy[:, :-1] * dt_i
        return np.hypot(rx, ry), valid

    def score(self, w: WindowSplit) -> dict[str, np.ndarray]:
        res, valid = self.pairs(w)
        n_pairs = valid.sum(axis=1)
        r = np.where(valid, res, 0.0)
        has = n_pairs > 0
        mean = np.zeros(len(w))
        mean[has] = r[has].sum(axis=1) / n_pairs[has]
        return {"residual_max": r.max(axis=1), "residual_mean": mean, "n_pairs": n_pairs.astype(np.int32)}


class KnnDistance:
    """Mean Euclidean distance to the k nearest reference windows.

    Candidates = the 4k nearest by a float32 matrix product (torch); their distances are recomputed in float64 and the
    k smallest kept (exact unless a true neighbour falls outside the 4k float32 candidates; checked against sklearn).
    """

    def __init__(self, reference: np.ndarray, k: int = K) -> None:
        self.k = k
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.ref = torch.from_numpy(reference.astype(np.float32)).to(self.device)
        self.ref_sq = (self.ref * self.ref).sum(dim=1)
        self.ref64 = reference.astype(np.float64)
        self.candidates = 4 * k

    def score(self, q: np.ndarray, chunk: int = 1024) -> np.ndarray:
        out = np.empty(len(q))
        for a in range(0, len(q), chunk):
            qt = torch.from_numpy(q[a : a + chunk].astype(np.float32)).to(self.device)
            d2 = (qt * qt).sum(dim=1, keepdim=True) + self.ref_sq[None, :] - 2.0 * qt @ self.ref.T
            cand = torch.topk(d2, self.candidates, dim=1, largest=False).indices.cpu().numpy()
            qd = q[a : a + chunk].astype(np.float64)
            diff = self.ref64[cand] - qd[:, None, :]
            exact = np.sort(np.sqrt((diff * diff).sum(axis=2)), axis=1)[:, : self.k]
            out[a : a + chunk] = exact.mean(axis=1)
        return out


def flat(w: WindowSplit) -> np.ndarray:
    """Flattened window with padding rows zero."""
    return (w.x * w.mask[..., None]).reshape(len(w), -1)


def knn_exactness_check(reference: np.ndarray, knn: KnnDistance, queries: np.ndarray) -> dict:
    """Max |Δ| between the torch kNN score and sklearn's exact float64 NearestNeighbors on a query sample."""
    nn = NearestNeighbors(n_neighbors=K, algorithm="brute").fit(reference.astype(np.float64))
    d, _ = nn.kneighbors(queries.astype(np.float64))
    ours = knn.score(queries)
    return {"n_queries": int(len(queries)), "max_abs_diff": float(np.abs(d.mean(axis=1) - ours).max()), "max_rel_diff": float((np.abs(d.mean(axis=1) - ours) / np.maximum(d.mean(axis=1), 1e-9)).max())}


def score_window(t: int) -> dict:
    t0 = time.time()
    store = WindowStore(t)
    train = store.load("train")
    rng = np.random.default_rng(REF_SEED)
    m = min(REF_SIZE, len(train))
    ref_idx = np.sort(rng.choice(len(train), size=m, replace=False))
    ref = flat(train)[ref_idx]
    ref_ids = train.ids[ref_idx]
    n_train = len(train)
    del train
    knn = KnnDistance(ref)
    forest = IsolationForest(n_jobs=8, **IFOREST).fit(ref)
    kin = KinematicResidual(store)
    out_dir = safe_dir(SCORES_DIR / f"T{t}")
    np.savez_compressed(out_dir / "reference_ids.npz", ids=ref_ids)
    prov = {"window": t, "train_windows": int(n_train), "reference_size": int(m), "splits": {}}
    for split in EVAL_SPLITS:
        w = store.load(split)
        x = flat(w)
        s = kin.score(w)
        s["knn5"] = knn.score(x)
        s["iforest"] = -forest.score_samples(x)
        np.savez_compressed(out_dir / f"{split}.npz", ids=w.ids, n=w.n.astype(np.int32), **{k: v for k, v in s.items()})
        prov["splits"][split] = {"windows": int(len(w)), "no_valid_pair_share": float((s["n_pairs"] == 0).mean())}
        if split == "val":
            sample = x[np.random.default_rng(1).choice(len(x), size=300, replace=False)]
            prov["knn_exactness_check"] = knn_exactness_check(ref, knn, sample)
        print(f"  T{t} {split}: {len(w)} windows ({time.time() - t0:.0f}s)", flush=True)
    prov["seconds"] = round(time.time() - t0, 1)
    prov["knn_device"] = str(knn.device)
    return prov


def main() -> None:
    prov = {
        "reference": {"size": REF_SIZE, "seed": REF_SEED, "rule": "numpy default_rng(seed).choice(n_train, size, replace=False), sorted; ids in scores/T<T>/reference_ids.npz"},
        "knn": {"k": K, "metric": "euclidean", "statistic": "mean of the k smallest distances"},
        "iforest": IFOREST,
        "residual": {"max_gap_s": MAX_GAP_S, "fill_no_valid_pair": 0.0},
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "windows": {},
    }
    for t in WINDOWS:
        prov["windows"][f"T{t}"] = score_window(t)
    (SCORES_DIR / "score_provenance.json").write_text(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
