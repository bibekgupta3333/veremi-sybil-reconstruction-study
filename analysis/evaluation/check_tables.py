"""Audit the TimesNet tables and the fixed-budget comparisons."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MIX = HERE.parent / "statistics/mix10_evaluation"
CONTROLS = HERE.parents[1] / "experiments/controls"
ATTACKS = ["gridsybil", "datareplay", "dosrandom", "dosdisruptive"]


def check():
    """Check rounded estimates against individual seeds and paired contrasts."""
    paper = (HERE.parents[1] / "docs/results.tex").read_text()
    windows = pd.read_csv(MIX / "windows.csv")
    bank = pd.read_csv(MIX / "bank.csv")
    folds = pd.read_csv(HERE.parent / "statistics/folds.csv")
    scores = pd.read_csv(CONTROLS / "per_seed.csv")
    summary = pd.read_csv(CONTROLS / "summary.csv")
    keys = ["model", "score", "attack"]
    assert len(scores) == 150 and not scores.duplicated(keys + ["seed"]).any()
    assert scores.groupby(keys).size().eq(3).all()
    avg = scores.groupby(keys)[["auroc", "ap", "fpr", "recall"]].mean()
    avg["sd"] = scores.groupby(keys).auroc.std()
    np.testing.assert_allclose(avg, summary.set_index(keys).loc[avg.index, avg.columns])
    for (model, metric, attack), value in avg.auroc.items():
        if model.startswith("prefix"):
            continue
        if attack == "gridsybil" and (metric != "mse" or model.startswith("common") or model.endswith("mixed")):
            assert f"{value:.3f}" in paper, (model, metric, attack, value)
    prefixes = scores.query("attack == 'gridsybil' and model.str.startswith('prefix')", engine="python")
    assert prefixes.benign.nunique() == prefixes.positive.nunique() == 1
    v = prefixes.groupby("model").auroc.mean()
    assert f"{v.min():.3f} to {v.max():.3f}" in paper

    def numbers(row):
        return [float(x) for x in re.findall(r"\d*\.\d+", row)]

    def compare(row, values):
        rounded = [float(f"{x:.3f}") for x in values]
        assert numbers(row) == rounded, (row, rounded)

    for attack in ATTACKS:
        b = bank[bank.attack == attack].groupby(["encoder", "bank"]).auroc
        assert b.size().eq(2).all()
        row = next(x for x in paper.splitlines() if x.lower().startswith(attack + " & 0."))
        compare(row, b.mean().tolist())
        knn = windows.query("attack == @attack and score == 'knn_k5' and not random")
        pairs = knn.pivot(index="seed", columns="training", values="auroc")
        delta = pairs.clean - pairs[attack]
        assert len(delta) == 3 and (delta > 0).all() and f"{delta.mean():.3f}" in paper

    for label, score, random in [("kNN-5", "knn_k5", False), ("Mahal.", "mahalanobis", False),
                                 ("Recon.", "recon", False), ("Init. kNN-5", "knn_k5", True)]:
        rows = [line for line in paper.splitlines() if line.startswith(label + " & $.")]
        assert len(rows) == 2
        for mixed, row in enumerate(rows):
            values = []
            for attack in ATTACKS:
                training = attack if mixed else "clean"
                samples = windows[(windows.attack == attack) & (windows.training == training)
                                  & (windows.random == random) & (windows.score == score)]
                assert sorted(samples.seed) == [0, 1, 2]
                values.extend([samples.auroc.mean(), samples.auroc.std()])
            compare(row, values)
    for name, random, mixed in [("Clean init.", True, False), ("Clean kNN", False, False),
                                ("Mix10 kNN", False, True), ("Mix10 init.", True, True)]:
        values = []
        for attack in ATTACKS:
            a = windows[(windows.attack == attack) & (windows.training == (attack if mixed else "clean"))
                        & (windows.random == random) & (windows.score == "knn_k5")]
            values.extend(a[["ap", "recall_01", "recall_1", "recall_5"]].mean())
        compare(next(line for line in paper.splitlines() if line.startswith(name + " &")), values)
    for label, score in [("Base", "length_start"), ("Base + ConvAE", "length_start+oc_convae"),
                         ("Base + kNN", "length_start+timesnet_pt")]:
        values = []
        for attack in ATTACKS:
            pair = folds[(folds.attack.str.lower() == attack) & (folds.score == score)]
            assert len(pair) == 1
            values.extend(pair[["within_recall", "pooled_recall"]].iloc[0])
        compare(next(line for line in paper.splitlines() if line.startswith(label + " &")), values)
    print("Verified 50 paired summaries, 32 TimesNet means and SDs, 16 bank cells and 64 operating entries and 24 diagnostic recalls.")


if __name__ == "__main__":
    check()
