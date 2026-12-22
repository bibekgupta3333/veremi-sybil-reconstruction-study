"""Point estimates on each attack against the same benign test windows."""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.baselines.f2md_windows import EVAL_SPLITS, SCORES_DIR, WINDOWS


def metrics(normal, attack, validation, lengths):
    y = np.r_[np.zeros(len(normal)), np.ones(len(attack))]
    scores = np.r_[normal, attack]
    matched, covered = 0.0, 0
    for n in np.unique(lengths):
        keep = lengths == n
        count = int(y[keep].sum())
        if 0 < count < keep.sum():
            matched += count * roc_auc_score(y[keep], scores[keep])
            covered += count
    fpr, recall, _ = roc_curve(y, scores, drop_intermediate=False)
    threshold = np.quantile(validation, 0.95)
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "matched_auroc": float(matched / covered) if covered else None,
        "attack_coverage": covered / len(attack),
        "ap": float(average_precision_score(y, scores)),
        "recall_at_cap": {
            str(cap): float(recall[fpr <= cap].max()) for cap in (0.001, 0.01, 0.05)
        },
        "validation_p95": float(threshold),
        "test_fpr_at_p95": float(np.mean(normal > threshold)),
        "test_recall_at_p95": float(np.mean(attack > threshold)),
    }


def evaluate(folder):
    with np.load(folder / "f2md.npz") as flags:
        index = {key: i for i, key in enumerate(flags["ids"])}
        n, flagged = flags["n"], flags["n_flagged"]
    if len(index) != len(n):
        raise ValueError("Duplicate F2MD window ID")
    rows = {}
    for split in EVAL_SPLITS:
        with np.load(folder / f"{split}.npz") as z:
            idx = np.array([index.pop(key) for key in z["ids"]])
            np.testing.assert_array_equal(n[idx], z["n"])
            rows[split] = {key: z[key] for key in ("knn5", "iforest", "residual_mean")}
            rows[split].update(
                f2md_frac=flagged[idx] / n[idx], length=-n[idx].astype(float)
            )
    if index:
        raise ValueError("Extra F2MD windows")
    return {
        split: {
            key: metrics(
                rows["test"][key],
                rows[split][key],
                rows["val"][key],
                -np.r_[rows["test"]["length"], rows[split]["length"]],
            )
            for key in rows["test"]
        }
        for split in EVAL_SPLITS
        if split.startswith("test_")
    }


if __name__ == "__main__":
    report = {f"T{t}": evaluate(SCORES_DIR / f"T{t}") for t in WINDOWS}
    (SCORES_DIR.parent / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
