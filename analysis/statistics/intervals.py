"""Sender-cluster uncertainty for the frozen models in the study."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from report_mix10_evaluation import ScoreBundle

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "evaluation/groups"))
import groups as g

CACHE = Path("src/data/experiments/cache")
if not CACHE.exists():
    CACHE = Path("experiments/cache")
WORK = Path("src/runs/paired_controls")
MIX = OUT / "mix10_evaluation"
ATTACKS = ["gridsybil", "datareplay", "dosrandom", "dosdisruptive"]


def data(kind, key):
    return np.load(CACHE / ("test_" + kind) / (key + ".npy"))


def row(name, values, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(name=name, mean=np.mean(values), sd=np.std(values, ddof=1), lo=lo, hi=hi,
                **{f"seed{k}": v for k, v in zip(range(3) if len(values) == 3 else [1, 2], values)})


class Population:
    """Pair sender draws across all scores on one fixed test population."""

    def __init__(self, attack, prefix=False):
        parts = []
        for label, kind in enumerate(["benign", attack]):
            veh = data(kind, "vehicle_key")
            if prefix:
                veh = veh[data(kind, "link_window_index") == 0]
            parts.append((np.full(len(veh), label), veh))
        self.y, self.vehicles = [np.concatenate(x) for x in zip(*parts)]
        assert set(parts[0][1]).isdisjoint(parts[1][1])
        self.boot = g.c.ClusterBootstrap(self.vehicles)
        self.results = {}

    def add(self, name, arr):
        scores = np.asarray(arr, dtype=float)
        est = np.array([roc_auc_score(self.y, s) for s in scores])
        draws = g.resample(self.y, scores, self.boot)
        self.results[name] = est, draws
        return row(name, est, draws)

    def contrast(self, a, b):
        return row(a + " minus " + b, *(x - y for x, y in zip(self.results[a], self.results[b])))


def controls():
    expected = pd.read_csv("experiments/controls/per_seed.csv")
    expected = expected[expected.attack == "gridsybil"].set_index(["model", "score", "seed"])
    files = [np.load(WORK / f"seed{k}/scores.npz") for k in range(3)]
    out = []
    for prefix in (False, True):
        pop = Population("gridsybil", prefix)
        names = [f"prefix{n}/mse" for n in [5, 10, 20, 32, 48, 64]] if prefix else [
            "common_clean/mse", "common_mixed/mse", "common_supervised/mse", "common_supervised/logit"]
        for name in names:
            r = pop.add(name, [np.r_[f[name + "/test_benign"], f[name + "/test_gridsybil"]] for f in files])
            for k in range(3):
                np.testing.assert_allclose(r[f"seed{k}"], expected.loc[(*name.split("/"), k), "auroc"])
            out.append(r)
        comparisons = [(i, 5) for i in range(5)] if prefix else [(0, 1), (0, 2), (2, 1), (3, 2)]
        out.extend(pop.contrast(names[a], names[b]) for a, b in comparisons)
    pd.DataFrame(out).to_csv(OUT / "controls.csv", index=False)


def banks(attack):
    runs = [ScoreBundle(attack, seed, False) for seed in (1, 2)]
    table = pd.read_csv(MIX / "bank.csv").set_index(["attack", "seed", "encoder", "bank"])
    pop = Population(attack)
    for split, kind in [("test", "benign"), ("test_" + attack, attack)]:
        ref = json.loads((Path("src/data/cache/all/T32_benign") / split / "ids.json").read_text())
        assert ref == data(kind, "window_id").astype(str).tolist()
        for run in runs:
            run.scores(split)
    out = []
    for encoder in ("clean", "mixed"):
        for bank in ("clean", "mixed"):
            scores = [np.r_[r.bank(encoder, "test")[bank], r.bank(encoder, "test_" + attack)[bank]] for r in runs]
            result = pop.add(encoder + "/" + bank, scores)
            for seed in (1, 2):
                np.testing.assert_allclose(result[f"seed{seed}"], table.loc[(attack, seed, encoder, bank), "auroc"])
            out.append(result)
        out.append(pop.contrast(encoder + "/clean", encoder + "/mixed"))
    return [dict(attack=attack, **v) for v in out]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(banks, a) for a in ATTACKS]
        controls()
        pd.DataFrame([v for job in jobs for v in job.result()]).to_csv(OUT / "banks.csv", index=False)
