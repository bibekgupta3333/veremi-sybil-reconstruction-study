"""Run with python -B. Only writes beside this script."""

from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score as auc

out = Path(__file__).resolve().parent
root = out.parents[2]
PRIVATE = Path("src/runs/analysis")
task = root / "src/runs/autoencoders"
data = root / "src/data/encoder_input"
refs = {(k, seed): v for k, seed, v in json.loads((out / "reference.json").read_text())}
rows = {}
checks = []


def record(line, model, t, s, attack, value):
    key = f"{model}|T{t}|{attack}"
    rows.setdefault((line, key), []).append(value)
    if (key, s) in refs:
        v = refs.pop((key, s))
        digits = 4 if model.startswith("supervised") else 3
        checks.append(f"{line} {key} {s} {v:.{digits}f} {value:.8f} {value-v:+.8f} {round(value,digits)==v}")


def point(line, model, t, s, y, x, val):
    threshold = np.quantile(val.astype(float), 0.95)
    alarm = x >= threshold if model == "supervised" else x > threshold
    for name, mask in [("recall", y), ("FPR", ~y)]:
        record(line, model + "_" + name, t, s, "GridSybil", alarm[mask].mean())


def labels(folder):
    d = {}
    for f in sorted((data / folder).glob("b*/*_info.json")):
        for w in json.loads(f.read_bytes())["windows"]:
            assert w["id"] not in d
            d[w["id"]] = bool(w["is_attack"])
    assert d, folder
    return d


def align(d, ids):
    ids = ids.astype(str).tolist()
    assert len(ids) == len(set(ids)) == len(d)
    return np.array([d[i] for i in ids])


def paired(b, a):
    return np.arange(len(b) + len(a)) >= len(b), np.concatenate([b, a])


for t in (48, 32, 64, 20, 10, 5):
    print("T", t, flush=True)
    folder = f"benign_gridsybil/T{t}" if t >= 48 else f"all/T{t}_benign_grid"
    test = labels(folder + "/test")
    if t in (48, 32):
        st = folder + ("_tvt" if t == 48 else "")
        sy, sv = labels(st + "/test"), labels(st + "/val")
    for s in range(4):
        if t in (48, 32):
            with np.load(PRIVATE / f"metrics/scores/supervised_T{t}_seed{s}.npz") as z:
                if t == 32:
                    d = PRIVATE / "other_rescore/scores"
                    y = align(sy, np.load(d / "supervised_t32_ids.npz")["grid_test"])
                    with np.load(d / f"supervised_t32_seed{s}.npz") as q:
                        x, error = q["grid_test__prob"], q["grid_test__error"]
                else:
                    y = align(sy, z["test_ids"])
                    x, error = z["test_prob"], z["test_error"]
                v = align(sv, z["val_ids"])
                record(313, "supervised_convae_head", t, s, "GridSybil", auc(y, x))
                record(314, "supervised_convae_recon", t, s, "GridSybil", auc(y, error))
                point(441, "supervised", t, s, y, x, z["val_prob"][~v])
        if t == 48:
            d = task / f"autoencoder/runs/seed{s}/mahalanobis_eval"
            with np.load(d / "test_scores.npz") as z:
                ids, x, m = z["ids"], z["recon_error"], z["mahalanobis"]
            val = np.load(d / "val_scores.npz")["recon_error"]
        else:
            d = task / f"autoencoder_t{t}/runs/seed{s}"
            if t != 64:
                d = d / "scores"
            name = "recon_error" if t == 64 else "reconstruction"
            ids = np.load(d / "test_ids.npy", allow_pickle=True)
            x, m, val = [np.load(d / (k + ".npy")) for k in ("test_" + name, "test_mahalanobis", "val_" + name)]
        y = align(test, ids)
        record(311, "unlabelled_convae_recon", t, s, "GridSybil", auc(y, x))
        record(312, "unlabelled_convae_maha", t, s, "GridSybil", auc(y, m))
        point(491, "unlabelled", t, s, y, x, val)
        if t > 32:
            continue
        with np.load(PRIVATE / f"oneclass_rescore/T{t}/seed{s}/scores.npz") as z:
            split, x, m = z["split"].astype("S24"), z["reconstruction"], z["mahalanobis"]
            b = split == b"test"
            for attack in ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"):
                a = split == ("test_" + attack.lower()).encode()
                y, score = paired(x[b], x[a])
                grid = attack == "GridSybil"
                record(304 if grid else 337, "oneclass_convae_recon", t, s, attack, auc(y, score))
                record(306 if grid else 340, "oneclass_convae_maha", t, s, attack, auc(y, paired(m[b], m[a])[1]))
                if grid:
                    point(440, "oneclass", t, s, y, score, x[split == b"val"])
assert not refs, refs
lines = [
    "line model|T|attack seed old recomputed delta rounds_same",
    *sorted(checks),
    "",
    "line model|T|attack mean sample_sd seed0 seed1 seed2 seed3",
]
for (line, key), v in sorted(rows.items()):
    assert len(v) == 4
    lines.append(f"{line} {key} " + " ".join(f"{a:.8f}" for a in (np.mean(v), np.std(v, ddof=1), *v)))
(out / "evidence.txt").write_text("\n".join(lines) + "\n")
