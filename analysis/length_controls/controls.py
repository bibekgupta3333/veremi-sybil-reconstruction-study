"""Length controls for per-stratum length analysis (A), incremental value over length (B), ghost vs own-track (C).

Run from the repo root with the training venv (CPU; no model is run, every input is read only):

    python analysis/length_controls/controls.py [--workers 6] [--reps 1000]

Reads saved scores and ghost flags under src/runs/analysis and labels under src/data.

Conventions (as in `other_rescore/common.py`, whose `RankAuc`, `ClusterBootstrap`, `WindowIds`, `ci`, `summarise` and
`BOOTSTRAP_SEED` = 20261205 are reused): positives = attack test windows, negatives = benign test windows of the same
input; higher score = more anomalous; ties count one half; n = real rows of the window; link start = crop index 0
parsed from the window id; cluster = sender vehicle key `<group>:<sender>`; 1000 cluster-bootstrap replicates, every
seed re-weighted by the same replicate and averaged (seed-mean statistic), percentile 95% interval.

A. Strata. Eq. (1) of the paper = length-matched AUROC: AUROC inside each exact n, weighted by the attack windows A_n,
   n with one class skipped. Reported per bin (n = 1, 2, 3, 4-8, 9 to T-1, T; at T = 5: 1, 2, 3, 4, 5): attack and
   benign counts, the bin's own length-matched AUROC (exact-n strata inside the bin, A_n weights, so Eq. (1) is the
   A-weighted mean of the bins) and the bin's share of Eq. (1)'s weight. Alternative weights over the same exact-n
   strata: benign-weighted (B_n), balanced (A_n B_n / (A_n + B_n), the inverse-variance-like weight of a
   Mantel-Haenszel / van Elteren combination, which no class can dominate), and Eq. (1) restricted to n >= 2 and n >= 4.
B. Incremental value. Logistic regression (L2, C = 100, lbfgs) of the label on base = [one-hot(n), link-start flag]
   vs full = base + cubic B-spline (5 knots, 7 columns) of the score's rank (average ranks / N over the pooled test
   windows of the pair; a label-free monotone transform). Out-of-fold predictions from 5-fold StratifiedGroupKFold
   (groups = sender vehicle, shuffle, random_state 20261205), the same folds for both models. Reported: OOF AUROC of
   base and full, their difference, OOF mean log-loss (nats per window) of both and the reduction base - full, with
   cluster-bootstrap CIs of the seed-mean differences (predictions held fixed: fold-refit variance is not included).
C. GridSybil ghost vs own-track. Own-track = the link's pseudonym is the attacker's genuine k = 1 pseudonym
   (`audit/ghost_audit.GenuinePseudonyms.is_genuine` on the parsed id; equal to `audit/ghost_flags_<input>.npz`
   wherever that file covers the windows, asserted). Raw and length-matched AUROC on all / ghost / own-track positives
   (same negatives) and the length-only rule on the same subsets; cluster-bootstrap CI of the seed-mean raw AUROC.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS / "other_rescore"))
sys.path.insert(0, str(ANALYSIS / "audit"))
from common import (  # noqa: E402
    BOOTSTRAP_SEED,
    INPUT_ROOT,
    ClusterBootstrap,
    InfoLabels,
    RankAuc,
    WindowIds,
    as_str,
    ci,
    summarise,
    write_json,
)

PARTS = HERE / "parts"
SEEDS = (0, 1, 2, 3)
ATTACKS = {"GridSybil": "test_gridsybil", "DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}
LR_C = 100.0
N_FOLDS = 5
SPLINE_KNOTS = 5
GHOST_FILES = {
    "all/T32_benign": Path("src/runs/analysis") / "audit/ghost_flags_all_T32_benign.npz",
    "all/T32_benign_grid": Path("src/runs/analysis") / "audit/ghost_flags_all_T32_benign_grid.npz",
    "benign_gridsybil/T64": Path("src/runs/analysis") / "audit/ghost_flags_benign_gridsybil_T64.npz",
    "benign_gridsybil/T48_benign": Path("src/runs/analysis") / "audit/ghost_flags_benign_gridsybil_T48_benign.npz",
}


# ------------------------------------------------------------------------------------------------ data
@dataclass
class Pair:
    """Negatives (benign test) + positives (one attack) of one run: ids, labels, n and one or more scores."""

    ids: np.ndarray
    y: np.ndarray
    n: np.ndarray
    scores: dict
    input_name: str

    def __post_init__(self) -> None:
        self.ids = as_str(self.ids)
        self.y = np.asarray(self.y).astype(np.int64)
        self.n = np.asarray(self.n).astype(np.int64)
        self.scores = {k: np.asarray(v, np.float64) for k, v in self.scores.items()}
        w = WindowIds.parse(self.ids)
        self.start = w.is_link_start
        self.vehicle = w.vehicle
        if not ((self.y == 0).any() and (self.y == 1).any()):
            raise ValueError("one class only")


def _split_pair(neg: tuple, pos: tuple, input_name: str) -> Pair:
    """neg / pos = (ids, n, {score: values})."""
    ids = np.r_[as_str(neg[0]), as_str(pos[0])]
    y = np.r_[np.zeros(len(neg[0]), int), np.ones(len(pos[0]), int)]
    n = np.r_[neg[1], pos[1]]
    return Pair(ids, y, n, {k: np.r_[neg[2][k], pos[2][k]] for k in neg[2]}, input_name)


def _mixed_pair(ids, n, scores: dict, y, input_name: str) -> Pair:
    """A mixed benign + GridSybil score file; y = 1 for GridSybil, rows of other classes dropped (none expected)."""
    y = np.asarray(y).astype(int)
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("mixed file with labels other than benign / GridSybil")
    return Pair(ids, y, n, scores, input_name)


class Sources:
    """Loaders: (model, T, attack, seed) -> Pair. Every path is read only."""

    INPUT_T = {64: "benign_gridsybil/T64", 48: "benign_gridsybil/T48_benign"}

    @staticmethod
    def seeds(model: str) -> tuple[int, ...]:
        return (0,) if model.startswith("timesnet") else SEEDS

    @classmethod
    def load(cls, model: str, t: int, attack: str, seed: int) -> Pair:
        return getattr(cls, model)(t, attack, seed)

    # one-class ConvAE ------------------------------------------------------------------------------
    @classmethod
    def oc_convae(cls, t: int, attack: str, seed: int) -> Pair:
        names = ("reconstruction", "mahalanobis")
        if t in (32, 20, 10, 5):
            z = np.load(Path("src/runs/analysis") / f"oneclass_rescore/T{t}/seed{seed}/scores.npz")
            sp = z["split"].astype(str)
            parts = []
            for s in ("test", ATTACKS[attack]):
                m = sp == s
                parts.append((z["id"][m], z["n_messages"][m], {k: z[k][m] for k in names}))
            return _split_pair(parts[0], parts[1], "all/T32_benign")
        if attack != "GridSybil":
            raise KeyError(attack)
        if t == 48:
            d = Path(f"src/runs/autoencoders/autoencoder_benign_t48/runs/seed{seed}/scores")
            parts = [(np.load(d / f"{p}_ids.npy", allow_pickle=True), np.load(d / f"{p}_n_messages.npy"), {k: np.load(d / f"{p}_{k}.npy") for k in names}) for p in ("test", "test_gridsybil")]
            return _split_pair(parts[0], parts[1], cls.INPUT_T[48])
        if t == 64:
            z = np.load(Path(f"src/runs/autoencoders/encoder/runs/ae-seed{seed}/scores_test.npz"))
            return _mixed_pair(z["id"], z["n_messages"], {"reconstruction": z["recon_error"], "mahalanobis": z["mahalanobis"]}, z["label"], cls.INPUT_T[64])
        raise KeyError(t)

    @classmethod
    def oc_convae_knn(cls, t: int, attack: str, seed: int) -> Pair:
        if t != 32:
            raise KeyError(t)
        z = np.load(Path("src/runs/analysis/length_controls") / f"knn_scores/seed{seed}.npz")
        sp = z["split"].astype(str)
        names = ("knn_k5", "knn_k10", "knn_k20", "reconstruction")
        parts = []
        for s in ("test", ATTACKS[attack]):
            m = sp == s
            parts.append((z["id"][m], z["n_messages"][m], {k: z[k][m] for k in names}))
        return _split_pair(parts[0], parts[1], "all/T32_benign")

    # masked AE -------------------------------------------------------------------------------------
    @classmethod
    def _mae(cls, enc: str, t: int, attack: str, seed: int) -> Pair:
        d = Path(f"src/runs/autoencoders/masked_autoencoder/runs/{enc}/T{t}-seed{seed}/scores")
        names = ("masked_recon", "full_recon", "mahalanobis")
        b = np.load(d / "test.npz")
        if t == 64:
            if attack != "GridSybil":
                raise KeyError(attack)
            y = InfoCache.get("benign_gridsybil/T64/test").column(as_str(b["ids"]), "is_attack")
            return _mixed_pair(b["ids"], b["n_messages"], {k: b[k] for k in names}, y, cls.INPUT_T[64])
        a = np.load(d / f"{ATTACKS[attack]}.npz")
        inp = cls.INPUT_T.get(t, "all/T32_benign")
        return _split_pair((b["ids"], b["n_messages"], {k: b[k] for k in names}), (a["ids"], a["n_messages"], {k: a[k] for k in names}), inp)

    @classmethod
    def mae_mlp(cls, t: int, attack: str, seed: int) -> Pair:
        return cls._mae("mlp", t, attack, seed)

    @classmethod
    def mae_resnet(cls, t: int, attack: str, seed: int) -> Pair:
        return cls._mae("resnet", t, attack, seed)

    # unlabelled ConvAE (GridSybil only; loaders of other_rescore/controls.py) ------------------------
    @classmethod
    def unl_convae(cls, t: int, attack: str, seed: int) -> Pair:
        if attack != "GridSybil":
            raise KeyError(attack)
        run = other_controls().UnlabelledRun(t, seed)
        inp = {64: "benign_gridsybil/T64", 48: "benign_gridsybil/T48"}.get(t, "all/T32_benign_grid")
        return _mixed_pair(run.ids, run.n, run.scores, run.labels(), inp)

    # supervised ConvAE ------------------------------------------------------------------------------
    @classmethod
    def sup_convae(cls, t: int, attack: str, seed: int) -> Pair:
        if t == 64:
            if attack != "GridSybil":
                raise KeyError(attack)
            z = np.load(Path(f"src/runs/autoencoders/autoencoder_st_t64/runs/seed{seed}/test_scores.npz"))
            return _mixed_pair(z["ids"], z["n_messages"], {"prob": z["prob"], "error": z["recon_error"]}, z["label"], "benign_gridsybil/T64")
        if t != 32:
            raise KeyError(t)
        sc = np.load(Path("src/runs/analysis") / f"other_rescore/scores/supervised_t32_seed{seed}.npz")
        ids = np.load(Path("src/runs/analysis") / "other_rescore/scores/supervised_t32_ids.npz")
        gids = as_str(ids["grid_test"])
        info = InfoCache.get("all/T32_benign_grid/test")
        gy = info.column(gids, "is_attack")
        gn = info.column(gids, "n_messages")
        names = ("prob", "error")
        if attack == "GridSybil":
            return _mixed_pair(gids, gn, {k: sc[f"grid_test__{k}"] for k in names}, gy, "all/T32_benign_grid")
        neg = gy == 0
        aids = as_str(ids[attack])
        an = InfoCache.get(f"all/T32_benign/{ATTACKS[attack]}").column(aids, "n_messages")
        return _split_pair((gids[neg], gn[neg], {k: sc[f"grid_test__{k}"][neg] for k in names}), (aids, an, {k: sc[f"{attack}__{k}"] for k in names}), "all/T32_benign_grid + all/T32_benign")

    # TimesNet ---------------------------------------------------------------------------------------
    @classmethod
    def _timesnet(cls, folder: str, attack: str) -> Pair:
        d = Path(f"src/runs/evaluation/all/T32_benign/{folder}/scores")
        names = ("knn_k5", "mahalanobis", "recon")
        b, a = np.load(d / "test.npz"), np.load(d / f"{ATTACKS[attack]}.npz")
        return _split_pair((b["ids"], b["n_real_rows"], {k: b[k] for k in names}), (a["ids"], a["n_real_rows"], {k: a[k] for k in names}), "all/T32_benign")

    @classmethod
    def timesnet_pt(cls, t: int, attack: str, seed: int) -> Pair:
        return cls._timesnet("model-t32b-seed0", attack)

    @classmethod
    def timesnet_ri(cls, t: int, attack: str, seed: int) -> Pair:
        return cls._timesnet("model-t32b-seed0-random-init", attack)


def other_controls():
    """`other_rescore/controls.py` imported under another name (this file is also called controls.py)."""
    import importlib.util

    if "other_rescore_controls" not in sys.modules:
        spec = importlib.util.spec_from_file_location("other_rescore_controls", ANALYSIS / "other_rescore" / "controls.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["other_rescore_controls"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["other_rescore_controls"]


class InfoCache:
    """InfoLabels per split folder, loaded once per process."""

    _store: dict = {}

    @classmethod
    def get(cls, split_dir: str) -> InfoLabels:
        if split_dir not in cls._store:
            cls._store[split_dir] = InfoLabels(INPUT_ROOT / split_dir)
        return cls._store[split_dir]


# ------------------------------------------------------------------------------------------------ A
class StrataAuc(RankAuc):
    """RankAuc that also returns the per-stratum AUROC and class weights (strata = exact n)."""

    def __init__(self, y, score, strata) -> None:
        super().__init__(y, score, strata)
        self.levels = np.unique(np.asarray(strata))

    def per_stratum(self, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, np.float64)
        a = np.bincount(self.group, weights=w * self.y, minlength=self.n_groups)
        b = np.bincount(self.group, weights=w * (1 - self.y), minlength=self.n_groups)
        cb = np.cumsum(b)
        f = self._stratum_first_group
        start = np.repeat(cb[f] - b[f], np.diff(np.r_[f, self.n_groups]))
        below = cb - b - start
        num = np.bincount(self.group_stratum, weights=a * (below + 0.5 * b), minlength=self.n_strata)
        a_s = np.bincount(self.group_stratum, weights=a, minlength=self.n_strata)
        b_s = np.bincount(self.group_stratum, weights=b, minlength=self.n_strata)
        with np.errstate(invalid="ignore", divide="ignore"):
            auc = num / (a_s * b_s)
        auc[(a_s == 0) | (b_s == 0)] = np.nan
        return auc, a_s, b_s


def bins_for(t: int) -> list[tuple[str, int, int]]:
    if t <= 8:
        return [(str(k), k, k) for k in (1, 2, 3)] + ([(f"4-{t - 1}" if t - 1 > 4 else "4", 4, t - 1)] if t - 1 >= 4 else []) + [(f"{t} (full)", t, t)]
    return [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-8", 4, 8), (f"9-{t - 1}", 9, t - 1), (f"{t} (full)", t, t)]


def combine(levels: np.ndarray, auc: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Weighted combinations of per-n AUROCs (strata with one class skipped)."""
    ok = np.isfinite(auc)

    def wavg(wt, sel=None):
        m = ok if sel is None else ok & sel
        if not m.any() or wt[m].sum() == 0:
            return None
        return float(np.sum(auc[m] * wt[m]) / wt[m].sum())

    bal = np.where(ok, a * b / np.maximum(a + b, 1e-12), 0.0)
    return {
        "eq1_attack_weighted": wavg(a),
        "benign_weighted": wavg(b),
        "balanced": wavg(bal),
        "eq1_n_ge_2": wavg(a, levels >= 2),
        "eq1_n_ge_4": wavg(a, levels >= 4),
        "n1_weight_share_eq1": float(a[ok & (levels == 1)].sum() / a[ok].sum()) if ok.any() else None,
        "n1_weight_share_balanced": float(bal[ok & (levels == 1)].sum() / bal[ok].sum()) if ok.any() else None,
        "coverage": float(a[ok].sum() / a.sum()),
    }


def strata_analysis(pair: Pair, score: str, t: int) -> tuple[dict, StrataAuc]:
    sa = StrataAuc(pair.y, pair.scores[score], pair.n)
    auc, a, b = sa.per_stratum()
    lv = sa.levels
    out = {"combined": combine(lv, auc, a, b), "raw": RankAuc(pair.y, pair.scores[score]).evaluate()[0], "bins": {}}
    out["length_start_matched"] = RankAuc(pair.y, pair.scores[score], pair.n * 2 + pair.start).evaluate()[0]
    ok = np.isfinite(auc)
    tot = a[ok].sum()
    for name, lo, hi in bins_for(t):
        m = (lv >= lo) & (lv <= hi)
        mo = m & ok
        out["bins"][name] = {
            "attack": int(a[m].sum()),
            "benign": int(b[m].sum()),
            "auroc_lm": float(np.sum(auc[mo] * a[mo]) / a[mo].sum()) if a[mo].sum() > 0 else None,
            "eq1_weight_share": float(a[mo].sum() / tot) if tot > 0 else None,
            "balanced_weight_share": None,
        }
    bal = np.where(ok, a * b / np.maximum(a + b, 1e-12), 0.0)
    for name, lo, hi in bins_for(t):
        m = (lv >= lo) & (lv <= hi)
        out["bins"][name]["balanced_weight_share"] = float(bal[m].sum() / bal.sum()) if bal.sum() > 0 else None
        sel = (pair.n >= lo) & (pair.n <= hi)
        y_b = pair.y[sel]
        ok_b = (y_b == 1).any() and (y_b == 0).any()
        out["bins"][name]["auroc_lsm"] = RankAuc(y_b, pair.scores[score][sel], pair.n[sel] * 2 + pair.start[sel]).evaluate()[0] if ok_b else None
    ge2 = pair.n >= 2
    out["length_start_matched_n_ge_2"] = RankAuc(pair.y[ge2], pair.scores[score][ge2], pair.n[ge2] * 2 + pair.start[ge2]).evaluate()[0] if ((pair.y[ge2] == 1).any() and (pair.y[ge2] == 0).any()) else None
    return out, sa


# ------------------------------------------------------------------------------------------------ B
class LengthIncrement:
    """Cross-fitted logistic regressions base = [one-hot n, link start] vs full = base + spline(rank score)."""

    def __init__(self, pair: Pair) -> None:
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.preprocessing import OneHotEncoder

        self.pair = pair
        oh = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(pair.n.reshape(-1, 1))
        self.base = np.c_[oh, pair.start.astype(float)]
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=BOOTSTRAP_SEED)
        self.folds = list(cv.split(self.base, pair.y, groups=pair.vehicle))

    @staticmethod
    def _fit_predict(x: np.ndarray, y: np.ndarray, folds) -> np.ndarray:
        from sklearn.linear_model import LogisticRegression

        p = np.empty(len(y))
        for tr, te in folds:
            m = LogisticRegression(C=LR_C, max_iter=3000, solver="lbfgs").fit(x[tr], y[tr])
            p[te] = m.predict_proba(x[te])[:, 1]
        return p

    def base_oof(self) -> np.ndarray:
        return self._fit_predict(self.base, self.pair.y, self.folds)

    def full_oof(self, score: str) -> np.ndarray:
        from scipy.stats import rankdata
        from sklearn.preprocessing import SplineTransformer

        r = rankdata(self.pair.scores[score]) / len(self.pair.y)
        sp = SplineTransformer(n_knots=SPLINE_KNOTS, degree=3).fit_transform(r.reshape(-1, 1))
        return self._fit_predict(np.c_[self.base, sp], self.pair.y, self.folds)


def logloss_terms(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ------------------------------------------------------------------------------------------------ C
class GhostFlags:
    """Own-track flag of GridSybil windows from the id rule, checked against the audit flag files."""

    def __init__(self) -> None:
        from ghost_audit import GenuinePseudonyms
        import audit_lib

        self.rule = GenuinePseudonyms.is_genuine
        self.parse = audit_lib.WindowId.parse
        self.files = {}
        for name, path in GHOST_FILES.items():
            z = np.load(path)
            self.files[name] = dict(zip(as_str(z["ids"]), z["own_track"].astype(bool)))

    def own_track(self, ids: np.ndarray) -> tuple[np.ndarray, dict]:
        own = np.asarray([self.rule(w.sender_pseudo, w.sender) for w in map(self.parse, ids)], bool)
        check = {}
        for name, flags in self.files.items():
            hit = np.asarray([i in flags for i in ids])
            if hit.any():
                f = np.asarray([flags[i] for i in ids[hit]])
                check[name] = {"windows_covered": int(hit.sum()), "mismatches": int((f != own[hit]).sum())}
        return own, check


# ------------------------------------------------------------------------------------------------ jobs
def job(spec: dict) -> dict:
    """One (model, score, T, attack) cell over its seeds: A (+ bootstrap), B (+ bootstrap), C if GridSybil."""
    t0 = time.time()
    model, score, t, attack, parts, reps = spec["model"], spec["score"], spec["t"], spec["attack"], spec["parts"], spec["reps"]
    seeds = Sources.seeds(model)
    pairs = {s: Sources.load(model, t, attack, s) for s in seeds}
    ref = pairs[seeds[0]]
    for s, p in pairs.items():
        if not (np.array_equal(p.ids, ref.ids) and np.array_equal(p.y, ref.y) and np.array_equal(p.n, ref.n)):
            raise ValueError(f"{model} T{t} {attack} seed {s}: windows differ from seed {seeds[0]}")
    out = {"model": model, "score": score, "T": t, "attack": attack, "seeds": list(seeds), "input": ref.input_name,
           "n_attack": int(ref.y.sum()), "n_benign": int((ref.y == 0).sum()), "n_clusters": int(len(np.unique(ref.vehicle)))}
    out["length_only"] = RankAuc(ref.y, -ref.n.astype(float)).evaluate()[0]
    boot = ClusterBootstrap(ref.vehicle, reps=reps, seed=BOOTSTRAP_SEED)
    if "A" in parts:
        per = {s: strata_analysis(p, score, t) for s, p in pairs.items()}
        out["A"] = {"per_seed": {s: v[0] for s, v in per.items()}}
        stat_keys = ("eq1_attack_weighted", "balanced", "eq1_n_ge_2", "benign_weighted")
        reps_arr = {k: np.empty(reps) for k in stat_keys}
        lv = per[seeds[0]][1].levels
        for r in range(reps):
            w = boot.weights(r)
            vals = {k: [] for k in stat_keys}
            for s in seeds:
                c = combine(lv, *per[s][1].per_stratum(w))
                for k in stat_keys:
                    vals[k].append(np.nan if c[k] is None else c[k])
            for k in stat_keys:
                reps_arr[k][r] = np.mean(vals[k])
        out["A"]["bootstrap_ci_seed_mean"] = {k: ci(v) for k, v in reps_arr.items()}
    if "B" in parts:
        b_per = {}
        oof = {}
        for s, p in pairs.items():
            li = LengthIncrement(p)
            pb = li.base_oof() if s == seeds[0] else oof[seeds[0]][0]
            pf = li.full_oof(score)
            oof[s] = (pb, pf)
            llb, llf = logloss_terms(p.y, pb), logloss_terms(p.y, pf)
            b_per[s] = {
                "auroc_base": RankAuc(p.y, pb).evaluate()[0],
                "auroc_full": RankAuc(p.y, pf).evaluate()[0],
                "logloss_base": float(llb.mean()),
                "logloss_full": float(llf.mean()),
            }
            b_per[s]["delta_auroc"] = b_per[s]["auroc_full"] - b_per[s]["auroc_base"]
            b_per[s]["logloss_reduction"] = b_per[s]["logloss_base"] - b_per[s]["logloss_full"]
            b_per[s]["logloss_reduction_total_nats"] = float(llb.sum() - llf.sum())
        y = ref.y
        rb = RankAuc(y, oof[seeds[0]][0])
        rf = {s: RankAuc(y, oof[s][1]) for s in seeds}
        llb = logloss_terms(y, oof[seeds[0]][0])
        llf = {s: logloss_terms(y, oof[s][1]) for s in seeds}
        d_auc, d_ll = np.empty(reps), np.empty(reps)
        for r in range(reps):
            w = boot.weights(r)
            ab = rb.evaluate(w)[0]
            d_auc[r] = np.mean([rf[s].evaluate(w)[0] - ab for s in seeds])
            lb = np.sum(w * llb) / w.sum()
            d_ll[r] = np.mean([lb - np.sum(w * llf[s]) / w.sum() for s in seeds])
        out["B"] = {
            "per_seed": b_per,
            "bootstrap_ci_seed_mean": {"delta_auroc": ci(d_auc), "logloss_reduction": ci(d_ll)},
            "folds": {"n_folds": N_FOLDS, "fold_sizes": [int(len(te)) for _, te in LengthIncrement(ref).folds], "random_state": BOOTSTRAP_SEED},
            "note": "base model is label-only-on-length; it is the same for every seed (fitted once on the shared windows)",
        }
    if "C" in parts and attack == "GridSybil":
        gf = GhostFlags()
        own, check = gf.own_track(ref.ids)
        pos = ref.y == 1
        own_w = pos & own
        ghost_w = pos & ~own
        neg = ref.y == 0
        subsets = {"all": neg | pos, "ghost": neg | ghost_w, "own_track": neg | own_w}
        c_per = {}
        for s, p in pairs.items():
            c_per[s] = {}
            for nm, m in subsets.items():
                c_per[s][nm] = {
                    "raw": RankAuc(p.y[m], p.scores[score][m]).evaluate()[0],
                    "length_matched": RankAuc(p.y[m], p.scores[score][m], p.n[m]).evaluate()[0],
                }
        lo = {nm: RankAuc(ref.y[m], -ref.n[m].astype(float)).evaluate()[0] for nm, m in subsets.items()}
        cis = {}
        for nm in ("ghost", "own_track"):
            m = subsets[nm]
            bs = ClusterBootstrap(ref.vehicle[m], reps=reps, seed=BOOTSTRAP_SEED)
            ras = [RankAuc(pairs[s].y[m], pairs[s].scores[score][m]) for s in seeds]
            v = np.empty(reps)
            for r in range(reps):
                w = bs.weights(r)
                v[r] = np.mean([x.evaluate(w)[0] for x in ras])
            cis[nm] = ci(v)
        out["C"] = {
            "n_ghost": int(ghost_w.sum()),
            "n_own_track": int(own_w.sum()),
            "flag_file_check": check,
            "per_seed": c_per,
            "length_only": lo,
            "bootstrap_ci_seed_mean_raw": cis,
        }
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summarise_cell(cell: dict) -> dict:
    """Seed means / sds of every per-seed number of A, B, C."""
    res = {}
    for part in ("A", "B", "C"):
        if part not in cell:
            continue
        per = cell[part]["per_seed"]
        flat: dict = {}
        for s in sorted(per, key=int):
            for k, v in _flatten(per[s]).items():
                flat.setdefault(k, []).append(v)
        res[part] = {k: summarise(v) for k, v in flat.items() if all(isinstance(x, (int, float)) or x is None for x in v)}
    return res


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, p + "."))
        else:
            out[p] = v
    return out


def specs(reps: int) -> list[dict]:
    """Every cell. AB = the paper's Tables 2-4 rows asked for (T = 32 and 5, T32 for TimesNet / supervised);
    C-only = the other GridSybil rows with per-window scores."""
    out = []

    def add(model, score, t, attacks, parts):
        for a in attacks:
            out.append({"model": model, "score": score, "t": t, "attack": a, "parts": parts if a == "GridSybil" else parts.replace("C", ""), "reps": reps})

    all4 = list(ATTACKS)
    for t in (32, 5):
        for sc in ("reconstruction", "mahalanobis"):
            add("oc_convae", sc, t, all4, "ABC")
        for m in ("mae_mlp", "mae_resnet"):
            add(m, "masked_recon", t, all4, "ABC")
        for sc in ("recon", "mahalanobis"):
            add("unl_convae", sc, t, ["GridSybil"], "ABC")
    add("sup_convae", "prob", 32, all4, "ABC")
    for m in ("timesnet_pt", "timesnet_ri"):
        for sc in ("knn_k5", "mahalanobis"):
            add(m, sc, 32, all4, "ABC")
    add("oc_convae_knn", "knn_k5", 32, all4, "ABC")
    for t in (64, 48, 20, 10):
        for sc in ("reconstruction", "mahalanobis"):
            add("oc_convae", sc, t, ["GridSybil"], "C")
    for t in (64, 48, 20, 10):
        for m in ("mae_mlp", "mae_resnet"):
            add(m, "masked_recon", t, ["GridSybil"], "C")
    for t in (64, 48, 20, 10):
        for sc in ("recon", "mahalanobis"):
            add("unl_convae", sc, t, ["GridSybil"], "C")
    for t in (64, 32):
        for sc in ("prob", "error") if t == 64 else ("error",):
            add("sup_convae", sc, t, ["GridSybil"], "C")
    for m in ("timesnet_pt", "timesnet_ri"):
        add(m, "recon", 32, ["GridSybil"], "C")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--only", default="", help="substring filter on '<model>|<score>|T<t>|<attack>'")
    p.add_argument("--exclude", default="", help="drop cells whose key contains this substring")
    p.add_argument("--out", default="controls.json", help="file name under parts/")
    args = p.parse_args()
    keys = [(s, f"{s['model']}|{s['score']}|T{s['t']}|{s['attack']}") for s in specs(args.reps)]
    todo = [s for s, k in keys if args.only in k and not (args.exclude and args.exclude in k)]
    t0 = time.time()
    cells = {}
    with ProcessPoolExecutor(args.workers) as pool:
        futs = {pool.submit(job, s): s for s in todo}
        for f in futs:
            s = futs[f]
            key = f"{s['model']}|{s['score']}|T{s['t']}|{s['attack']}"
            cell = f.result()
            cell["summary"] = summarise_cell(cell)
            cells[key] = cell
            print(f"{key}: {cell['seconds']}s ({time.time() - t0:.0f}s total)", flush=True)
    name = args.out
    write_json(PARTS / name, {"cells": cells, "reps": args.reps, "bootstrap_seed": BOOTSTRAP_SEED, "seconds": round(time.time() - t0, 1)})
    print(f"wrote {PARTS / name}")


if __name__ == "__main__":
    main()
