"""T32 window operating points. Run from repository root."""

import os
import sys
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "metrics"))
import metrics as m
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

c = m.length_controls()
CAPS = (1, 10, 50)


def evaluate(y, scores, val=None):
    scores = np.asarray(scores, dtype=float)
    assert np.isfinite(scores).all() and scores.shape == y.shape
    neg = np.sort(scores[y == 0])
    pos = np.sort(scores[y == 1])
    out = dict(ap=average_precision_score(y, scores))
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    for cap in CAPS:
        # Strictly exceed the first excluded negative, keeping entire tie groups.
        for mode, reference in [("roc", neg), ("val", val)]:
            if reference is None:
                continue
            key = f"{mode}_{cap}permil"
            if mode == "roc":
                threshold = neg[-1 - len(neg) * cap // 1000]
            else:
                assert len(val) and np.isfinite(val).all()
                threshold = np.quantile(val, 1 - cap / 1000)
                out[key + "_calibration_rate"] = np.mean(val > threshold)
            out[key + "_recall"] = np.mean(pos > threshold)
            out[key + "_fpr"] = np.mean(neg > threshold)
            if mode == "roc":
                last = np.flatnonzero(fpr <= cap / 1000)[-1]
                assert (out[key + "_fpr"], out[key + "_recall"]) == (fpr[last], tpr[last])
    return out


def process(attack):
    rows = []
    loader = m.Loader()

    def add(name, runs, diagnostic=False):
        row = dict(
            T=32,
            attack=attack,
            score=name,
            diagnostic=diagnostic,
            benign=int(np.sum(ref.y == 0)),
            attack_windows=int(ref.y.sum()),
            seeds=len(runs),
        )
        for key in runs[0]:
            values = [r[key] for r in runs]
            row[key] = np.mean(values)
            if len(values) > 1:
                row[key + "_sd"] = np.std(values, ddof=1)
        rows.append(row)
        print(
            attack,
            name,
            *(
                round(float(row[k]), 5)
                for k in ("ap", "roc_1permil_recall", "roc_10permil_recall", "roc_50permil_recall", "roc_10permil_fpr")
            ),
            flush=True,
        )

    ref = loader.load("simple", "f2md", 32, attack)
    add("length", [evaluate(ref.y, -ref.n.astype(float), -ref.val_n.astype(float))])
    add("F2MD", [evaluate(ref.y, ref.scores[0], ref.val[0])])
    combined = {}
    for model, score in [
        ("timesnet_pt", "knn_k5"),
        ("timesnet_ri", "knn_k5"),
        ("oc_convae", "reconstruction"),
        ("mae_resnet", "masked_recon"),
    ]:
        row = loader.load(model, score, 32, attack)
        if model.startswith("timesnet"):
            for seed in (1, 2):
                folder = f"model-t32b-seed{seed}" + ("-random-init" if model.endswith("ri") else "")
                pair = c.Sources._timesnet(folder, attack)
                assert np.array_equal(pair.ids, row.ids) and np.array_equal(pair.n, row.n)
                assert np.array_equal(pair.y, row.y)
                row.scores[seed] = pair.scores[score]
                with np.load(f"src/runs/evaluation/all/T32_benign/{folder}/scores/val.npz") as z:
                    row.val[seed] = z[score].astype(float)
        if not np.array_equal(row.ids, ref.ids):
            idx = np.argsort(row.ids)
            order = idx[np.searchsorted(row.ids[idx], ref.ids)]
            assert len(np.unique(order)) == len(row.ids) == len(ref.ids)
            assert np.array_equal(row.ids[order], ref.ids)
            row.n, row.y = row.n[order], row.y[order]
            row.scores = {s: v[order] for s, v in row.scores.items()}
        assert np.array_equal(row.n, ref.n) and np.array_equal(row.y, ref.y)
        add(model + "_" + score, [evaluate(row.y, v, row.val[s]) for s, v in row.scores.items()])
        if model in ("oc_convae", "timesnet_pt"):
            combined[model] = row.scores

    pair = c.Pair(ref.ids, ref.y, ref.n, {}, ref.input_name)
    li = c.LengthIncrement(pair)
    add("length_start", [evaluate(pair.y, li.base_oof())], True)
    for model, scores in combined.items():
        pair.scores = scores
        add("length_start+" + model, [evaluate(pair.y, li.full_oof(s)) for s in scores], True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [r for batch in pool.map(process, c.ATTACKS) for r in batch]
    with (HERE / "aggregate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
