"""Compare trained and random encoders with identical k and seed on the archived clean scores."""

import csv
from pathlib import Path
from statistics import mean, stdev


class NeighborComparison:
    """Summarize all prespecified neighborhood sizes in the clean report."""

    def __init__(self):
        source = Path(__file__).with_name("clean_t32_auroc.csv")
        with source.open() as stream:
            self.values = {
                (r["attack"], r["score"], int(r["seed"]), r["encoder"]): float(r["auroc"])
                for r in csv.DictReader(stream)
            }
        assert len(self.values) == 144

    def export(self):
        with Path(__file__).with_name("neighbors.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["attack", "k", "random", "trained", "paired_gain", "gain_sd", "positive_seeds"])
            for attack in ("gridsybil", "datareplay", "dosrandom", "dosdisruptive"):
                for k in (5, 10, 20):
                    random, trained = [
                        [self.values[attack, f"knn_k{k}", seed, mode] for seed in range(3)]
                        for mode in ("random", "trained")
                    ]
                    gains = [t - r for t, r in zip(trained, random)]
                    writer.writerow(
                        [attack, k, mean(random), mean(trained), mean(gains), stdev(gains), sum(g > 0 for g in gains)]
                    )


if __name__ == "__main__":
    NeighborComparison().export()
