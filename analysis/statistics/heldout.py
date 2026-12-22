"""Audit T32 transfer using the intersection of the original test manifests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from intervals import CACHE, OUT, WORK, data, g

INPUT = Path("src/data/encoder_input/all")
ATTACKS = ["DataReplay", "DoSRandom", "DoSDisruptive"]


class Cohort:
    """Compare assigned and observed sender sets, preserving the original splits."""

    def __init__(self):
        self.folds = {}
        self.observed = {}
        root = INPUT / "T32_benign_grid"
        for model, folder in (("original", root), ("fixed", INPUT / "T32_benign")):
            manifest = json.loads((folder / "metadata.json").read_text())["split"]["vehicle_ids"]
            folds = {k: set(v) for k, v in manifest.items()}
            self.folds[model] = folds
            assert sum(map(len, folds.values())) == len(set.union(*folds.values()))
            for part in ("train", "val"):
                if model == "original":
                    keys = {w["scenario"].rsplit("_", 1)[1] + ":" + str(w["sender"])
                            for f in (root / part / "b32").glob("*_info.json")
                            for w in json.loads(f.read_bytes())["windows"]}
                else:
                    keys = set()
                    for category in ("benign", "gridsybil"):
                        keys.update(np.load(CACHE /
                                            f"{part}_{category}/vehicle_key.npy"))
                assert keys and keys <= folds[part]
                self.observed[model, part] = keys
        self.shared = self.folds["fixed"]["test"] & self.folds["original"]["test"]
        self.audit = []
        self.population = json.loads((WORK / "population.json").read_text())

    def select(self, kind):
        ids = data(kind, "window_id")
        assert hashlib.sha256(ids).hexdigest() == self.population["test_" + kind]["order"]
        ids = ids.astype(str)
        keys = data(kind, "vehicle_key")
        np.testing.assert_array_equal(keys, g.c.WindowIds.parse(ids).vehicle)
        assert len(set(ids)) == len(ids)
        use = np.isin(keys, list(self.shared))
        for model, folds in self.folds.items():
            assert set(keys) <= set.union(*folds.values())
            for part in ("train", "val"):
                for source, members in [("manifest", folds[part]), ("observed", self.observed[model, part])]:
                    hit = np.isin(keys, list(members))
                    assert not (hit & use).any()
                    self.audit.append([kind, model, part, source, len(set(keys[hit])), hit.sum(),
                                       len(set(keys[use])), use.sum(), int((hit & use).sum())])
        return ids[use], data(kind, "n_messages")[use], use


def metrics(neg, pos, n0, n1):
    """Compute raw and attack-weighted exact-length AUROC with independent rank checks."""
    def auc(b, a):
        b = np.sort(b)
        return (b.searchsorted(a) + b.searchsorted(a, "right")).mean() / (2 * len(b))

    raw = auc(neg, pos)
    np.testing.assert_allclose(raw, roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))],
                                                  np.r_[neg, pos]), atol=1e-12, rtol=0)
    assert set(n1) <= set(n0)
    matched = sum(auc(neg[n0 == k], pos[n1 == k]) * (n1 == k).sum() for k in np.unique(n1)) / len(pos)
    return raw, matched


def transfer():
    cohort = Cohort()
    b, n0, keep = cohort.select("benign")
    rows = []
    for attack in ATTACKS:
        kind = attack.lower()
        a, n1, use = cohort.select(kind)
        for regime in ("original", "fixed"):
            for seed in range(4 if regime == "original" else 3):
                if regime == "original":
                    pair = g.c.Sources.sup_convae(32, attack, seed)
                    idx = pd.Index(pair.ids)
                    order = idx.get_indexer(np.r_[b, a])
                    assert idx.is_unique and (order >= 0).all()
                    np.testing.assert_array_equal(pair.y[order], np.r_[np.zeros(len(b)), np.ones(len(a))])
                    np.testing.assert_array_equal(pair.n[order], np.r_[n0, n1])
                    neg, pos = np.split(pair.scores["prob"][order], [len(b)])
                else:
                    with np.load(WORK / f"seed{seed}/scores.npz") as scores:
                        neg = scores["common_supervised/logit/test_benign"][keep]
                        pos = scores["common_supervised/logit/test_" + kind][use]
                rows.append([attack, regime, seed, len(b), len(a), *metrics(neg, pos, n0, n1)])
    results = pd.DataFrame(rows, columns=["attack", "regime", "seed", "benign", "positive", "auroc", "matched"])
    audit = pd.DataFrame(cohort.audit, columns=["kind", "model", "partition", "source", "prior_sender_overlap",
                                              "prior_window_overlap", "senders", "windows", "retained_overlap"])
    print(results.groupby(["attack", "regime"])[["auroc", "matched"]].agg(["mean", "std"]).round(6))
    print(audit.query("model == 'original' and partition == 'val'").to_string(index=False))
    audit.to_csv(OUT / "overlap.csv", index=False)
    results.to_csv(OUT / "transfer.csv", index=False)


if __name__ == "__main__":
    transfer()
