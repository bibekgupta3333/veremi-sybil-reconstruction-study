"""Run at repo root with -B after groups.py and groups.py --mixed."""

from collections import defaultdict, Counter
from groups import c, OUT, json, np

audit = {}
for prefix, source in [("", "timesnet_pt"), ("mixed_", "sup_convae")]:
    scenarios = defaultdict(set)
    labels = defaultdict(set)
    neg = None
    block = {}
    for attack in c.ATTACKS:
        p = c.Sources.load(source, 32, attack, 0)
        keys = set(p.vehicle[p.y == 0])
        if neg is None:
            neg = keys
        assert keys == neg
        pos = set(p.vehicle[p.y == 1])
        for i, key, y in zip(p.ids, p.vehicle, p.y):
            scenario = i.split("/")[0]
            group = scenario.split("_")[-1]
            assert group in ("0709", "1416")
            assert key == group + ":" + i.split("#")[-2].split("-")[-1]
            scenarios[key].add(scenario)
            labels[key].add(attack if y else "benign")
        d = json.loads((OUT / (prefix + attack + ".json")).read_text())
        assert d["config"]["length_score"] == "-n before pooling"
        # Independent tie-aware check of length direction.
        auc = (
            np.mean(
                [
                    (np.sum(p.n[p.y == 0] > n) + 0.5 * np.sum(p.n[p.y == 0] == n)) * np.sum(p.n[p.y == 1] == n)
                    for n in np.unique(p.n[p.y == 1])
                ]
            )
            * len(np.unique(p.n[p.y == 1]))
            / ((p.y == 0).sum() * p.y.sum())
        )
        np.testing.assert_allclose(auc, d["all"]["window"]["models"]["length"]["mean"])
        block[attack] = dict(negative=len(keys), positive=len(pos), conflicts=len(keys & pos), length_auc=float(auc))
        if attack == "GridSybil":
            for row in d["genuine"].values():
                assert all(
                    m["ci95"]["n_reps"] == 1000 for section in ("models", "differences") for m in row[section].values()
                )
    audit[source] = dict(
        by_attack=block,
        unique_keys=len(labels),
        scenarios_per_key=dict(Counter(map(len, scenarios.values()))),
        binary_conflicts=sum("benign" in s and len(s) > 1 for s in labels.values()),
        multiple_attack_types=sum(len(s - {"benign"}) > 1 for s in labels.values()),
        label_sets=dict(Counter(",".join(sorted(s)) for s in labels.values())),
    )
print(audit)
(OUT / "sender_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
