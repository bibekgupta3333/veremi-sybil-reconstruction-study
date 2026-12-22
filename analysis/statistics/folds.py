"""Repeat the original T32 sender-grouped fits, retaining held-out folds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
OPERATING = OUT.parent / "evaluation/operating"
sys.path.insert(0, str(OPERATING))
import run


def measure(y, scores):
    """Keep tied scores together and select the strict empirical 1% FPR cap."""
    b = np.sort(scores[y == 0])
    threshold = b[-1 - len(b) // 100]
    return [roc_auc_score(y, scores), (scores[y == 1] > threshold).mean(), (b > threshold).mean()]


def analyze(attack):
    """Match the source ordering before constructing StratifiedGroupKFold."""
    loader = run.m.Loader()
    ref = loader.load("simple", "f2md", 32, attack)
    pair = run.c.Pair(ref.ids, ref.y, ref.n, {}, ref.input_name)
    fit = run.c.LengthIncrement(pair)
    for train, test in fit.folds:
        assert set(pair.vehicle[train]).isdisjoint(pair.vehicle[test])
    predictions = {"length_start": [fit.base_oof()]}
    for model, score in (("oc_convae", "reconstruction"), ("timesnet_pt", "knn_k5")):
        row = loader.load(model, score, 32, attack)
        if model == "timesnet_pt":
            for seed in (1, 2):
                data = run.c.Sources._timesnet(f"model-t32b-seed{seed}", attack)
                assert np.array_equal(data.ids, row.ids)
                row.scores[seed] = data.scores[score]
        idx = np.argsort(row.ids)
        order = idx[np.searchsorted(row.ids[idx], ref.ids)]
        assert np.array_equal(row.ids[order], ref.ids) and np.array_equal(row.y[order], ref.y)
        pair.scores = {k: v[order] for k, v in row.scores.items()}
        predictions["length_start+" + model] = [fit.full_oof(k) for k in sorted(pair.scores)]
    reference = pd.read_csv(OPERATING / "aggregate.csv").set_index(["attack", "score"])
    result = []
    for model, scores in predictions.items():
        pooled = np.mean([measure(pair.y, s) for s in scores], axis=0)
        np.testing.assert_allclose(pooled[1], reference.loc[(attack, model), "roc_10permil_recall"], atol=1e-10)
        within = []
        for _, test in fit.folds:
            within.append(np.mean([measure(pair.y[test], s[test]) for s in scores], axis=0))
        result.append([attack, model, *pooled, *np.mean(within, axis=0)])
    return result


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as executor:
        rows = [r for group in executor.map(analyze, ["GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"]) for r in group]
    pd.DataFrame(rows, columns=["attack", "score", "pooled_auc", "pooled_recall", "pooled_fpr",
                               "within_auc", "within_recall", "within_fpr"]).to_csv(OUT / "folds.csv", index=False)
