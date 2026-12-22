"""Saved-score loaders and metrics for the operating-point analysis."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS / "other_rescore"))
from common import BOOTSTRAP_SEED, INPUT_ROOT, ClusterBootstrap, InfoLabels, RankAuc, WindowIds, as_str, ci, summarise, write_json  # noqa: E402

SEEDS = (0, 1, 2, 3)
ATTACK_SPLIT = {"GridSybil": "test_gridsybil", "DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}
OTHER = ("DataReplay", "DoSRandom", "DoSDisruptive")
SIMPLE = {"f2md": "F2MD checks (share of flagged messages)", "residual": "Kinematic residual (mean)", "knn5": "Raw kNN-5", "iforest": "Isolation Forest"}
TARGET_FPR = 0.01
VAL_Q = 0.99
READ_FILES: set[str] = set()


def track(path) -> Path:
    """Records a file as an input (hashed into provenance.json)."""
    p = Path(path)
    READ_FILES.add(str(p))
    return p


def npload(path, **kw):
    return np.load(track(path), **kw)


def length_controls():
    """`length_controls/controls.py` imported under its own name (its Sources are the paper rows' test loaders)."""
    if "cv2_controls" not in sys.modules:
        spec = importlib.util.spec_from_file_location("cv2_controls", ANALYSIS / "length_controls" / "controls.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cv2_controls"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["cv2_controls"]


class Info:
    """InfoLabels per split folder (and link labels), loaded once per process; info files are tracked."""

    _store: dict = {}
    _links: dict = {}

    @classmethod
    def get(cls, split_dir: str) -> InfoLabels:
        if split_dir not in cls._store:
            for f in sorted((INPUT_ROOT / split_dir).glob("*/*_info.json")):
                track(f)
            cls._store[split_dir] = InfoLabels(INPUT_ROOT / split_dir)
        return cls._store[split_dir]

    @classmethod
    def links(cls, split_dir: str) -> dict:
        if split_dir not in cls._links:
            cls._links[split_dir] = cls.get(split_dir).link_labels()
        return cls._links[split_dir]


# ------------------------------------------------------------------------------------------------ row data
@dataclass
class RowData:
    """Test windows (shared by every seed) + per-seed test scores and benign val scores of one paper row."""

    ids: np.ndarray
    y: np.ndarray
    n: np.ndarray
    scores: dict  # seed -> (N,)
    val: dict = field(default_factory=dict)  # seed -> benign val scores
    val_n: np.ndarray | None = None  # benign val n (length-only threshold)
    val_mixed: dict = field(default_factory=dict)  # seed -> label-free mixed val scores
    input_name: str = ""
    notes: list = field(default_factory=list)


def _cat(neg, pos):
    return np.r_[neg, pos]


class Loader:
    """(model, score, T, attack) -> RowData. Test windows come from `length_controls.Sources` where it covers the row."""

    MAE_VAL = "src/runs/autoencoders/masked_autoencoder/runs/{enc}/T{t}-seed{s}/scores/val.npz"

    def __init__(self) -> None:
        self.cv = length_controls()

    # test windows through length_controls -------------------------------------------------------------
    def _cv_rows(self, model: str, score: str, t: int, attack: str, seeds) -> RowData:
        pairs = {}
        for s in seeds:
            pairs[s] = self.cv.Sources.load(model, t, attack, s)
        ref = pairs[seeds[0]]
        for s, p in pairs.items():
            if not (np.array_equal(p.ids, ref.ids) and np.array_equal(p.y, ref.y) and np.array_equal(p.n, ref.n)):
                raise ValueError(f"{model} T{t} {attack} seed {s}: windows differ from seed {seeds[0]}")
        return RowData(ref.ids, ref.y, ref.n, {s: p.scores[score] for s, p in pairs.items()}, input_name=ref.input_name)

    def _track_cv_files(self, model: str, t: int, attack: str, seeds) -> None:
        """Files the length_controls loaders read (tracked for provenance)."""
        a = ATTACK_SPLIT[attack]
        for s in seeds:
            if model == "oc_convae":
                if t <= 32:
                    track(Path("src/runs/analysis") / f"oneclass_rescore/T{t}/seed{s}/scores.npz")
                elif t == 48:
                    for p in ("test", "test_gridsybil"):
                        for k in ("ids", "n_messages", "reconstruction", "mahalanobis"):
                            track(f"src/runs/autoencoders/autoencoder_benign_t48/runs/seed{s}/scores/{p}_{k}.npy")
                else:
                    track(f"src/runs/autoencoders/encoder/runs/ae-seed{s}/scores_test.npz")
            elif model in ("mae_mlp", "mae_resnet"):
                enc = model.split("_")[1]
                track(f"src/runs/autoencoders/masked_autoencoder/runs/{enc}/T{t}-seed{s}/scores/test.npz")
                if t != 64:
                    track(f"src/runs/autoencoders/masked_autoencoder/runs/{enc}/T{t}-seed{s}/scores/{a}.npz")
            elif model == "unl_convae":
                if t == 64:
                    for k in ("ids", "n_messages", "recon_error", "mahalanobis"):
                        track(f"src/runs/autoencoders/autoencoder_t64/runs/seed{s}/test_{k}.npy")
                    track(f"src/runs/autoencoders/autoencoder_t64/runs/seed{s}/summary.json")
                elif t == 48:
                    track(f"src/runs/autoencoders/autoencoder/runs/seed{s}/mahalanobis_eval/test_scores.npz")
                    track(f"src/runs/autoencoders/autoencoder/runs/seed{s}/mahalanobis_eval/metrics.json")
                else:
                    for k in ("ids", "n_messages", "reconstruction", "mahalanobis"):
                        track(f"src/runs/autoencoders/autoencoder_t{t}/runs/seed{s}/scores/test_{k}.npy")
                    track(f"src/runs/autoencoders/autoencoder_t{t}/runs/seed{s}/summary.json")
            elif model == "sup_convae":
                if t == 64:
                    track(f"src/runs/autoencoders/autoencoder_st_t64/runs/seed{s}/test_scores.npz")
                else:
                    track(Path("src/runs/analysis") / f"other_rescore/scores/supervised_t32_seed{s}.npz")
                    track(Path("src/runs/analysis") / "other_rescore/scores/supervised_t32_ids.npz")
            elif model.startswith("timesnet"):
                folder = "model-t32b-seed0" if model == "timesnet_pt" else "model-t32b-seed0-random-init"
                d = Path(f"src/runs/evaluation/all/T32_benign/{folder}/scores")
                track(d / "test.npz")
                track(d / f"{a}.npz")
        if model in ("mae_mlp", "mae_resnet") and t == 64:
            Info.get("benign_gridsybil/T64/test")
        if model == "unl_convae":
            Info.get({64: "benign_gridsybil/T64/test", 48: "benign_gridsybil/T48/test"}.get(t, "all/T32_benign_grid/test"))
        if model == "sup_convae" and t == 32:
            Info.get("all/T32_benign_grid/test")
            if attack != "GridSybil":
                Info.get(f"all/T32_benign/{a}")

    # benign val -----------------------------------------------------------------------------------
    def _val_oc(self, t: int, score: str, s: int) -> tuple[np.ndarray, np.ndarray | None]:
        if t <= 32:
            z = npload(Path("src/runs/analysis") / f"oneclass_rescore/T{t}/seed{s}/scores.npz")
            m = z["split"].astype(str) == "val"
            return z[score][m].astype(np.float64), z["n_messages"][m].astype(np.int64)
        if t == 48:
            d = Path(f"src/runs/autoencoders/autoencoder_benign_t48/runs/seed{s}/scores")
            return npload(d / f"val_{score}.npy").astype(np.float64), npload(d / "val_n_messages.npy").astype(np.int64)
        z = npload(f"src/runs/autoencoders/encoder/runs/ae-seed{s}/scores_val.npz")
        key = {"reconstruction": "recon_error", "mahalanobis": "mahalanobis"}[score]
        return z[key].astype(np.float64), None

    def _val_unl(self, t: int, score: str, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(val scores, val n, val is_attack); labels from the split's info (T64 / T48: the train split the val draw
        comes from; T <= 32: link labels of all/T32_benign_grid val, the same vehicle split)."""
        if t == 64:
            d = Path(f"src/runs/autoencoders/autoencoder_t64/runs/seed{s}")
            ids = as_str(npload(d / "val_ids.npy", allow_pickle=True))
            sc = npload(d / {"recon": "val_recon_error.npy", "mahalanobis": "val_mahalanobis.npy"}[score]).astype(np.float64)
            n = npload(d / "val_n_messages.npy").astype(np.int64)
            y = Info.get("benign_gridsybil/T64/train").column(ids, "is_attack")
        elif t == 48:
            z = npload(f"src/runs/autoencoders/autoencoder/runs/seed{s}/mahalanobis_eval/val_scores.npz")
            ids = as_str(z["ids"])
            sc = z[{"recon": "recon_error", "mahalanobis": "mahalanobis"}[score]].astype(np.float64)
            n = z["n_messages"].astype(np.int64)
            y = Info.get("benign_gridsybil/T48/train").column(ids, "is_attack")
        else:
            d = Path(f"src/runs/autoencoders/autoencoder_t{t}/runs/seed{s}/scores")
            ids = as_str(npload(d / "val_ids.npy", allow_pickle=True))
            sc = npload(d / {"recon": "val_reconstruction.npy", "mahalanobis": "val_mahalanobis.npy"}[score]).astype(np.float64)
            n = npload(d / "val_n_messages.npy").astype(np.int64)
            links = Info.links("all/T32_benign_grid/val")
            y = np.asarray([links[i.rpartition("#")[0]] for i in ids])
        return sc, n, y

    def _sup_file(self, t: int, s: int):
        return npload(Path("src/runs/analysis/metrics") / f"scores/supervised_T{t}_seed{s}.npz", allow_pickle=False)

    def _sup_val(self, t: int, score: str, s: int) -> tuple[np.ndarray, np.ndarray]:
        z = self._sup_file(t, s)
        ids = as_str(z["val_ids"])
        info = {64: "benign_gridsybil/T64/train", 48: "benign_gridsybil/T48_tvt/val"}.get(t, f"all/T{t}_benign_grid/val")
        y = Info.get(info).column(ids, "is_attack")
        if not np.array_equal(Info.get(info).column(ids, "n_messages"), z["val_n"]):
            raise ValueError(f"supervised T{t} seed {s}: val n differs from info")
        m = y == 0
        return z[f"val_{score}"][m], z["val_n"][m].astype(np.int64)

    # rows -----------------------------------------------------------------------------------------
    def load(self, model: str, score: str, t: int, attack: str) -> RowData:
        seeds = (0,) if model.startswith(("timesnet", "mix10", "simple")) else SEEDS
        if model in ("oc_convae", "mae_mlp", "mae_resnet", "unl_convae", "timesnet_pt", "timesnet_ri") or (model == "sup_convae" and t in (64, 32)):
            self._track_cv_files(model, t, attack, seeds)
            row = self._cv_rows(model, score, t, attack, seeds)
        elif model == "sup_convae":
            row = self._sup_rows(score, t, attack)
        elif model == "mix10":
            row = self._mix10_row(score, attack)
        elif model == "simple":
            row = self._simple_row(score, t, attack)
        elif model == "length_only":
            row = self._length_row(t, attack)
        else:
            raise KeyError(model)
        self._attach_val(row, model, score, t, seeds)
        return row

    def _attach_val(self, row: RowData, model: str, score: str, t: int, seeds) -> None:
        if model == "oc_convae":
            for s in seeds:
                row.val[s], vn = self._val_oc(t, score, s)
                if vn is not None:
                    row.val_n = vn
            if row.val_n is None:  # T64: same benign val windows as the masked AE T64 cell (count asserted)
                vn = npload(self.MAE_VAL.format(enc="mlp", t=t, s=0))["n_messages"].astype(np.int64)
                if len(vn) != len(row.val[seeds[0]]):
                    raise ValueError("T64 one-class val count != masked AE T64 val count")
                row.val_n = vn
                row.notes.append("val scores of src/runs/autoencoders/encoder ae-seed<k> carry no ids / n: length-only val n from the masked AE T64 val (same 12,149 benign val windows, count asserted)")
        elif model in ("mae_mlp", "mae_resnet"):
            enc = model.split("_")[1]
            for s in seeds:
                z = npload(self.MAE_VAL.format(enc=enc, t=t, s=s))
                row.val[s] = z[score].astype(np.float64)
                row.val_n = z["n_messages"].astype(np.int64)
        elif model == "unl_convae":
            for s in seeds:
                sc, n, y = self._val_unl(t, score, s)
                row.val[s] = sc[y == 0]
                row.val_mixed[s] = sc
                row.val_n = n[y == 0]
            row.notes.append("unlabelled: the package's val is mixed (benign + GridSybil, no label in training); val p99 here = benign val windows (labels used for the threshold only); val_mixed_p99 = the label-free rule")
        elif model == "sup_convae":
            for s in seeds:
                row.val[s], row.val_n = self._sup_val(t, {"prob": "prob", "error": "error"}[score], s)
            row.notes.append("supervised: val p99 = benign windows of the labelled val split (the paper's operating point is the val 5%-FPR / max-F1 threshold); val scores from supervised_scores.py (inference)")
        elif model in ("timesnet_pt", "timesnet_ri"):
            folder = "model-t32b-seed0" if model == "timesnet_pt" else "model-t32b-seed0-random-init"
            z = npload(f"src/runs/evaluation/all/T32_benign/{folder}/scores/val.npz")
            row.val[0] = z[score].astype(np.float64)
            row.val_n = z["n_real_rows"].astype(np.int64)
        elif model == "length_only":
            pass  # set by _length_row
        elif model in ("mix10", "simple"):
            pass  # set by their loaders

    def _sup_rows(self, score: str, t: int, attack: str) -> RowData:
        if attack != "GridSybil":
            raise KeyError(attack)
        info = "benign_gridsybil/T48_tvt/test" if t == 48 else f"all/T{t}_benign_grid/test"
        ref = None
        scores = {}
        for s in SEEDS:
            z = self._sup_file(t, s)
            ids = as_str(z["test_ids"])
            if ref is None:
                y = Info.get(info).column(ids, "is_attack")
                if not np.array_equal(Info.get(info).column(ids, "n_messages"), z["test_n"]):
                    raise ValueError(f"supervised T{t}: test n differs from info")
                ref = (ids, y, z["test_n"].astype(np.int64))
            elif not np.array_equal(ids, ref[0]):
                raise ValueError(f"supervised T{t} seed {s}: test ids differ")
            scores[s] = z[f"test_{score}"]
        return RowData(ref[0], ref[1], ref[2], scores, input_name=info.rsplit("/", 1)[0])

    def _mix10_row(self, score: str, attack: str) -> RowData:
        a = ATTACK_SPLIT[attack]
        d = Path(f"src/runs/evaluation/all/T32_mix10_{a[5:]}/model-t32m10-{a[5:]}-seed0/scores")
        b, p = npload(d / "test.npz"), npload(d / f"{a}.npz")
        ids = _cat(as_str(b["ids"]), as_str(p["ids"]))
        y = _cat(np.zeros(len(b["ids"]), int), np.ones(len(p["ids"]), int))
        n = _cat(b["n_real_rows"], p["n_real_rows"]).astype(np.int64)
        row = RowData(ids, y, n, {0: _cat(b[score], p[score]).astype(np.float64)}, input_name=f"all/T32_benign (encoder trained on all/T32_mix10_{a[5:]})")
        v = npload(d / "val.npz")
        clean = set(as_str(npload("src/runs/evaluation/all/T32_benign/model-t32b-seed0/scores/val.npz")["ids"]))
        vid = as_str(v["ids"])
        benign = np.asarray([i in clean for i in vid])
        row.val[0] = v[score][benign].astype(np.float64)
        row.val_n = v["n_real_rows"][benign].astype(np.int64)
        row.val_mixed[0] = v[score].astype(np.float64)
        row.notes.append(f"contaminated TimesNet: val is mixed ({int(benign.sum())} benign + {int((~benign).sum())} contaminant windows, contaminant = val ids not in the clean run's benign val); val p99 = benign val windows, val_mixed_p99 = the stored rule's population")
        return row

    # simple baselines ------------------------------------------------------------------------------
    @staticmethod
    def simple_split(t: int, split: str) -> dict:
        """ids, n and the four paper scores of one split of all/T<T>_benign (F2MD joined by id)."""
        z = npload(Path("src/runs/analysis") / f"simple_baselines/scores/T{t}/{split}.npz")
        f = SimpleCache.f2md(t)
        ids = as_str(z["ids"])
        idx = np.asarray([f["pos"][i] for i in ids])
        n = z["n"].astype(np.int64)
        if not np.array_equal(f["n"][idx], n):
            raise ValueError(f"T{t} {split}: F2MD n differs from window n")
        return {
            "ids": ids,
            "n": n,
            "f2md": f["n_flagged"][idx].astype(np.float64) / n,
            "residual": z["residual_mean"].astype(np.float64),
            "knn5": z["knn5"].astype(np.float64),
            "iforest": z["iforest"].astype(np.float64),
        }

    def _simple_row(self, score: str, t: int, attack: str) -> RowData:
        b, p = SimpleCache.split(t, "test"), SimpleCache.split(t, ATTACK_SPLIT[attack])
        ids = _cat(b["ids"], p["ids"])
        row = RowData(ids, _cat(np.zeros(len(b["ids"]), int), np.ones(len(p["ids"]), int)), _cat(b["n"], p["n"]), {0: _cat(b[score], p[score])}, input_name=f"all/T{t}_benign")
        v = SimpleCache.split(t, "val")
        row.val[0], row.val_n = v[score], v["n"]
        return row

    def _length_row(self, t: int, attack: str) -> RowData:
        """Length only (-n) on the one-class test windows of T (the paper's Length-only rows)."""
        oc = self._cv_rows("oc_convae", "reconstruction", t, attack, (0,))
        self._track_cv_files("oc_convae", t, attack, (0,))
        row = RowData(oc.ids, oc.y, oc.n, {0: -oc.n.astype(np.float64)}, input_name=oc.input_name)
        if t <= 32:
            _, vn = self._val_oc(t, "reconstruction", 0)
        else:
            vn = npload(self.MAE_VAL.format(enc="mlp", t=t, s=0))["n_messages"].astype(np.int64)
        row.val[0], row.val_n = -vn.astype(np.float64), vn
        return row


class SimpleCache:
    _f2md: dict = {}
    _split: dict = {}

    @classmethod
    def f2md(cls, t: int) -> dict:
        if t not in cls._f2md:
            z = npload(Path("src/runs/analysis") / f"simple_baselines/scores/T{t}/f2md.npz")
            ids = as_str(z["ids"])
            cls._f2md[t] = {"pos": {i: k for k, i in enumerate(ids)}, "n": z["n"].astype(np.int64), "n_flagged": z["n_flagged"]}
        return cls._f2md[t]

    @classmethod
    def split(cls, t: int, split: str) -> dict:
        if (t, split) not in cls._split:
            cls._split[(t, split)] = Loader.simple_split(t, split)
        return cls._split[(t, split)]


# ------------------------------------------------------------------------------------------------ metrics
