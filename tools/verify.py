"""Check the paper package offline, using only the standard library."""

import base64
import csv
import math
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = ROOT / "analysis/statistics"
CONTROLS = ROOT / "experiments/controls"


def require(condition, label):
    """Fail on inconsistent data even when Python assertions are disabled."""
    if not condition:
        raise ValueError(label)


def rows(name, directory=RESULTS):
    """Load one named CSV."""
    with (directory / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_files():
    """Confirm the offline downloads match the release."""
    html = (DOCS / "supplement.html").read_text()
    downloads = re.findall(r'download="([^"]+)" href="data:text/csv;base64,([^"]+)"', html)
    files = {p.name: p for d in (RESULTS, RESULTS / "mix10_evaluation", CONTROLS) for p in d.glob("*.csv")}
    require(len(downloads) == len(set(n for n, _ in downloads)) == 13, "CSV count")
    for name, encoded in downloads:
        require(base64.b64decode(encoded, validate=True) == files[name].read_bytes(), name)


def verify_results():
    """Recompute seed aggregates and selected reported contrasts."""
    seeds = rows("per_seed.csv", CONTROLS)
    groups = rows("summary.csv", CONTROLS)
    require(len(seeds) == 150 and len(groups) == 50, "control counts")
    for group in groups:
        sample = [r for r in seeds if all(r[k] == group[k] for k in ("model", "score", "attack"))]
        require(sorted(r["seed"] for r in sample) == ["0", "1", "2"], group)
        values = [float(r["auroc"]) for r in sample]
        require(math.isclose(statistics.mean(values), float(group["auroc"]), abs_tol=1e-9), group)
        require(math.isclose(statistics.stdev(values), float(group["sd"]), abs_tol=1e-9), group)
    overlaps = rows("overlap.csv")
    require(len(overlaps) == 32 and all(int(r["retained_overlap"]) == 0 for r in overlaps), "sender overlap")
    for regime, expected in [("original", "0.726"), ("fixed", "0.322")]:
        values = [float(r["auroc"]) for r in rows("transfer.csv")
                  if r["attack"] == "DoSRandom" and r["regime"] == regime]
        require(f"{statistics.mean(values):.3f}" == expected, regime)
    singleton = next(r for r in rows("singleton.csv") if r["period"] == "all")
    require(math.isclose(float(singleton["rate"]), 3107 / 60142), "singleton rate")
    folds = {r["score"]: r for r in rows("folds.csv") if r["attack"] == "DoSRandom"}
    for key, expected in [("length_start", (0.176, 0.0)), ("length_start+oc_convae", (0.987, 0.987))]:
        require(tuple(round(float(folds[key][k]), 3) for k in ("pooled_recall", "within_recall")) == expected, key)
    for row in rows("banks.csv"):
        require(math.isclose(float(row["mean"]), (float(row["seed1"]) + float(row["seed2"])) / 2,
                             abs_tol=1e-9), row)


if __name__ == "__main__":
    verify_files()
    verify_results()
    print("Passed offline checks for 13 CSVs, controls, transfer, overlap, folds and banks.")
