"""Run from repository root with python -B. CPU, saved scores only."""

import sys
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "length_controls"))
import controls as c
from common import BOOTSTRAP_REPS

mixed = "--mixed" in sys.argv


def load(attack):
    scores = {}
    ref = None
    for model, fields in (
        [("pretrained", ["knn_k5"]), ("random", ["knn_k5"]), ("oc_convae_knn", ["knn_k5", "reconstruction"])]
        if not mixed
        else [("sup_convae", ["prob"])] + ([("unl_convae", ["recon"])] if attack == "GridSybil" else [])
    ):
        for seed in range(3 if model in ("pretrained", "random") else 4):
            if model in ("pretrained", "random"):
                suffix = "-random-init" if model == "random" else ""
                p = c.Sources._timesnet(f"model-t32b-seed{seed}{suffix}", attack)
            else:
                p = c.Sources.load(model, 32, attack, seed)
            if ref is None:
                ref = p
                lookup = {k: i for i, k in enumerate(p.ids)}
                assert len(lookup) == len(p.ids)
            idx = slice(None)
            if not np.array_equal(ref.ids, p.ids):
                idx = np.empty(len(ref.ids), int)
                assert len(set(p.ids)) == len(p.ids) == len(idx), model
                idx[[lookup[k] for k in p.ids]] = np.arange(len(idx))
            assert np.array_equal(p.y[idx], ref.y) and np.array_equal(p.n[idx], ref.n), model
            for key in fields:
                scores.setdefault(model.replace("_convae_knn", "_convae") + "_" + key, []).append(p.scores[key][idx])
    scores["length"] = [-ref.n.astype(float)]
    return ref, {k: np.array(v) for k, v in scores.items()}


def groups(p, scores, mask):
    y, veh = p.y[mask], p.vehicle[mask]
    values = {k: v[:, mask] for k, v in scores.items()}
    yield "window", y, veh, values
    for name, keys in [("link", c.WindowIds.parse(p.ids[mask]).track), ("sender", veh)]:
        _, first, inv, count = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
        assert np.array_equal(y[first][inv], y) and np.array_equal(veh[first][inv], veh)
        order = inv.argsort(kind="stable")
        starts = np.cumsum(count) - count
        for method, op in [("mean", np.add), ("max", np.maximum)]:
            pooled = {k: op.reduceat(v[:, order], starts, axis=1) for k, v in values.items()}
            if method == "mean":
                pooled = {k: v / count for k, v in pooled.items()}
            yield name + "_" + method, y[first], veh[first], pooled


def resample(y, arr, boot):
    # Each cell counts positive-negative wins (ties count half) for a sender pair.
    pos, neg = [np.unique(boot.index[y == i]) for i in (1, 0)]
    weights = np.array([np.bincount(d, minlength=boot.n_clusters) for d in boot.draws], float)
    wp, wn = weights[:, pos], weights[:, neg]
    counts = np.bincount(boot.index)
    denom = (wp @ counts[pos]) * (wn @ counts[neg])
    order = np.argsort(boot.index, kind="stable")
    pieces = np.split(order, np.cumsum(counts)[:-1])
    ni = np.concatenate([pieces[j] for j in neg])
    starts = np.cumsum(counts[neg]) - counts[neg]
    wins = np.zeros((len(pos), len(neg)))
    for s in arr:
        b = s[ni]
        for row, j in enumerate(pos):
            a = np.sort(s[pieces[j]])
            w = len(a) - 0.5 * (a.searchsorted(b, "left") + a.searchsorted(b, "right"))
            wins[row] += np.add.reduceat(w, starts)
    wins /= len(arr)
    np.testing.assert_allclose(
        wins.sum() / ((y == 1).sum() * (y == 0).sum()), np.mean([roc_auc_score(y, s) for s in arr])
    )
    draws = ((wp @ wins) * wn).sum(axis=1) / denom
    for r in (0, 499, 999):
        np.testing.assert_allclose(draws[r], np.mean([c.RankAuc(y, s).evaluate(boot.weights(r))[0] for s in arr]))
    return draws


def evaluate(y, veh, scores, bootstrap):
    result = dict(negative=int(sum(y == 0)), positive=int(sum(y == 1)), models={})
    if bootstrap:
        boot = c.ClusterBootstrap(veh)
    points, draws = {}, {}
    for name, arr in scores.items():
        auc = np.array([roc_auc_score(y, s) for s in arr])
        points[name] = auc
        row = result["models"][name] = dict(
            per_seed=auc.tolist(), mean=float(auc.mean()), sd=float(auc.std(ddof=1)) if len(auc) > 1 else None
        )
        if bootstrap:
            draws[name] = resample(y, arr, boot)
            assert np.isfinite(draws[name]).all()
            row["ci95"] = c.ci(draws[name])
    for a, b in [
        ("pretrained_knn_k5", "random_knn_k5"),
        ("pretrained_knn_k5", "oc_convae_knn_k5"),
        ("pretrained_knn_k5", "oc_convae_reconstruction"),
    ] + [(k, "length") for k in scores if k != "length"]:
        if a not in scores:
            continue
        d = result.setdefault("differences", {})[a + " minus " + b] = {
            "mean": float(points[a].mean() - points[b].mean())
        }
        if len(points[a]) == len(points[b]):
            d["per_seed"] = (points[a] - points[b]).tolist()
        if bootstrap:
            d["ci95"] = c.ci(draws[a] - draws[b])
    return result


def main():
    for attack in [a for a in sys.argv[1:] if a != "--mixed"] or c.ATTACKS:
        if attack == "--mixed":
            continue
        p, scores = load(attack)
        assert not set(p.vehicle[p.y == 1]).intersection(p.vehicle[p.y == 0])
        subsets = {"all": np.ones(len(p.y), bool)}
        out = {}
        if attack == "GridSybil":
            own, check = c.GhostFlags().own_track(p.ids)
            assert not any(v["mismatches"] for v in check.values())
            out["audit"] = check
            subsets["genuine"] = (p.y == 0) | own
        for subset, mask in subsets.items():
            out[subset] = {}
            for unit, y, v, s in groups(p, scores, mask):
                row = evaluate(y, v, s, False)
                print(attack, subset, unit, *[round(m["mean"], 5) for m in row["models"].values()])
                out[subset][unit] = row
        if attack == "GridSybil":
            for unit, y, v, s in groups(p, scores, subsets["genuine"]):
                out["genuine"][unit] = evaluate(y, v, s, True)
                print("CI", unit)
        save(attack, out)


def save(attack, out):
    out["config"] = dict(
        T=32,
        length_score="-n before pooling",
        bootstrap_seed=c.BOOTSTRAP_SEED,
        reps=BOOTSTRAP_REPS,
        seeds="TimesNet 0-2, ConvAE 0-3, length deterministic",
        pooling="mean or maximum over windows directly within link or group:sender",
        interval="paired sender percentile, fixed seeds averaged after AUROC",
    )
    (OUT / (("mixed_" if mixed else "") + attack + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
