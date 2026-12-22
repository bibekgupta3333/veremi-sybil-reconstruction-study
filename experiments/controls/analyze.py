"""Validate all paired outputs, then score attack-specific test populations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from prepare import ATTACKS, WORK

HERE = Path(__file__).resolve().parent


def metrics(benign, attack, val):
    """Choose a deterministic strict threshold with at most 1% validation FPR."""
    cut = np.sort(val)[-1 - len(val) // 100]
    y = np.r_[np.zeros(len(benign)), np.ones(len(attack))]
    score = np.r_[benign, attack]
    assert np.isfinite(score).all() and np.isfinite(val).all()
    assert (val > cut).sum() <= len(val) // 100
    # Independently check AUROC by counting correctly ordered pairs with half credit for ties.
    b = np.sort(benign)
    auc = roc_auc_score(y, score)
    np.testing.assert_allclose(auc, (b.searchsorted(attack) + b.searchsorted(attack, "right")).mean() / (2 * len(b)))
    return dict(benign=len(b), positive=len(attack), auroc=auc, ap=average_precision_score(y, score),
                threshold=cut, val_fpr=(val > cut).mean(), fpr=(benign > cut).mean(), recall=(attack > cut).mean())


def evaluate(seed, cohort, replay):
    root = WORK / f"seed{seed}"
    receipt = json.loads((root / "receipt.json").read_text())
    run = json.loads((root / "run.json").read_text())
    assert run["seed"] == seed and run["steps"] == 4096 and run["batch"] == 512
    assert len(run["models"]) == 13 and len(receipt) == 16
    for name, expected in receipt.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    for name, fit in run["models"].items():
        assert len(fit["history"]) == 8 and np.isfinite(fit["history"]).all()
        assert name + ".pt" in receipt
    with np.load(root / "scores.npz") as scores:
        pairs = sorted({tuple(k.split("/")[:2]) for k in scores.files})
        assert len(pairs) == 17
        for model, score in pairs:
            mode = model.split("_")[0]
            receiver = mode in ("oracle", "observable")
            def get(key):
                a = scores[f"{model}/{score}/{key}"]
                expected = replay[mode + "_" + key] if receiver else cohort[key][
                    "links" if model.startswith("prefix") else "windows"]
                assert a.shape == (expected,)
                return a
            for attack in ATTACKS[:1] if receiver else ATTACKS:
                yield dict(seed=seed, model=model, score=score, attack=attack,
                           **metrics(get("test_benign"), get("test_" + attack), get("val_benign")))


def summarize():
    cohort, replay = [json.loads((WORK / f"{k}.json").read_text()) for k in ("population", "replay")]
    df = pd.DataFrame([row for seed in range(3) for row in evaluate(seed, cohort, replay)])
    keys = ["model", "score", "attack"]
    assert len(df) == 3 * (11 * 4 + 6) and df.groupby(keys).seed.nunique().eq(3).all()
    df.to_csv(HERE / "per_seed.csv", index=False)
    summary = df.groupby(keys).agg(auroc=("auroc", "mean"), sd=("auroc", "std"), ap=("ap", "mean"),
                                   fpr=("fpr", "mean"), recall=("recall", "mean")).reset_index()
    summary.to_csv(HERE / "summary.csv", index=False)
    print(summary.query("attack == 'gridsybil'").round(4).to_string(index=False))


if __name__ == "__main__":
    summarize()
