"""Refresh the paper operating-point table from saved aggregate values."""

import csv
from pathlib import Path


class OperatingTable:
    """Emit the T32 comparison in manuscript order."""

    attacks = ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive")
    columns = ("ap", "roc_1permil_recall", "roc_10permil_recall", "roc_50permil_recall")
    names = {
        "length": "Length",
        "F2MD": "F2MD",
        "oc_convae_reconstruction": "ConvAE",
        "mae_resnet_masked_recon": "TabResnet",
        "timesnet_ri_knn_k5": "Random kNN",
        "timesnet_pt_knn_k5": "Trained kNN",
        "length_start": "Base",
        "length_start+oc_convae": "Base + ConvAE",
        "length_start+timesnet_pt": "Base + kNN",
    }

    def render(self):
        with Path(__file__).with_name("operating").joinpath("aggregate.csv").open() as stream:
            rows = {(r["attack"], r["score"]): r for r in csv.DictReader(stream)}
        lines = []
        for code, label in self.names.items():
            if code == "length_start":
                lines.append(r"\midrule")
            cells = [label]
            for attack in self.attacks:
                row = rows[attack, code]
                cells.extend(f"{float(row[key]):.3f}".removeprefix("0") for key in self.columns)
            lines.append(" & ".join(cells) + r" \\")
        return "\n".join(lines)


if __name__ == "__main__":
    print(OperatingTable().render())
