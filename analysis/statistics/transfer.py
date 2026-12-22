"""Check score direction, query identity and composition of test populations."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from heldout import transfer

from intervals import OUT, WORK, data, g


def singleton():
    vehicle = data("benign", "vehicle_key")
    n = data("benign", "n_messages")
    rows = []
    for period in ["all", "0709", "1416"]:
        use = np.ones(len(n), bool) if period == "all" else np.char.startswith(vehicle, period + ":")
        boot = g.c.ClusterBootstrap(vehicle[use])
        counts = np.bincount(boot.index)
        singles = np.bincount(boot.index, weights=n[use] == 1)
        samples = [singles[d].sum() / counts[d].sum() for d in boot.draws]
        rows.append([period, len(counts), use.sum(), int(singles.sum()), singles.sum() / use.sum(),
                     *np.quantile(samples, [.025, .975])])
    pd.DataFrame(rows, columns=["period", "senders", "windows", "singleton", "rate", "lo", "hi"]).to_csv(
        OUT / "singleton.csv", index=False)


def decompose():
    rows = []
    flags = g.c.GhostFlags()
    for seed in range(3):
        p = g.c.Sources._timesnet(f"model-t32b-seed{seed}", "GridSybil")
        own, check = flags.own_track(p.ids)
        assert not any(v["mismatches"] for v in check.values())
        scores = p.scores["knn_k5"]
        values = []
        for mask in (~own, own):
            select = (p.y == 0) | mask
            values.extend([int(p.y[select].sum()), roc_auc_score(p.y[select], scores[select])])
        a, x, b, y = values
        total = roc_auc_score(p.y, scores)
        np.testing.assert_allclose((a*x+b*y)/(a+b), total, atol=1e-12, rtol=0)
        rows.append([seed, *values, total])
    pd.DataFrame(rows, columns=["seed", "ghost_n", "ghost", "genuine_n", "genuine", "overall"]).to_csv(
        OUT / "decomposition.csv", index=False)


if __name__ == "__main__":
    singleton()
    transfer()
    decompose()
