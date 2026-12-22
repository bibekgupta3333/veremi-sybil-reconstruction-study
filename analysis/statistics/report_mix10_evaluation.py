"""Audit saved T32 scores, including seed 0, then report paired contamination effects."""

from pathlib import Path
import hashlib
import io
import json
import tarfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ATTACKS = ("gridsybil", "datareplay", "dosrandom", "dosdisruptive")
SCORES = ("knn_k5", "knn_k10", "knn_k20", "mahalanobis", "recon")
ROOT = Path("src/runs/evaluation/all")
ARCHIVES = ROOT / "mix10_archives"


class ScoreBundle:
    """Read evaluation files from either a verified archive or a restored run."""

    def __init__(self, attack, seed, random):
        self.name = f"model-t32m10-{attack}-seed{seed}" if attack else f"model-t32b-seed{seed}"
        suffix = "-random-init" if random else ""
        folder = "T32_mix10_" + attack if attack else "T32_benign"
        self.path = ROOT / folder / (self.name + suffix)
        self.files = {}
        if not self.path.exists():
            archive = ARCHIVES / (self.name + suffix + ".tgz")
            if hashlib.sha256(archive.read_bytes()).hexdigest() != archive.with_suffix(".sha256").read_text().strip():
                raise ValueError(archive)
            with tarfile.open(archive, mode="r|gz") as stream:
                for member in stream:
                    if member.isfile() and (member.name.endswith(".npz") or member.name.endswith("summary.json")):
                        self.files[str(Path(member.name))] = stream.extractfile(member).read()
        self.summary = json.loads(self.read("summary.json"))
        s = self.summary
        run = Path("src/runs/pretraining/all") / folder
        if not attack and seed:
            run = run / "replicates"
        ckpt = run / self.name / "best.pt"
        if not (
            s["seed"] == seed
            and s["random_init"] == random
            and not s["smoke"]
            and not s["metadata_check"]["problems"]
            and s["events"]["labels_read_after_scores"]
            and s["eval_settings"]["recon_passes"] == 4
            and s["fits"]["knn"]["bank_size"] == 200000
            and s["fits"]["knn"]["bank_seed"] == seed
            and s["checkpoint"]["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
        ):
            raise ValueError("Invalid run provenance " + self.name)

    def read(self, key):
        return self.files[key] if self.files else (self.path / key).read_bytes()

    def scores(self, split):
        with np.load(io.BytesIO(self.read("scores/" + split + ".npz"))) as data:
            ids = data["ids"]
            lengths = data["n_real_rows"]
            ref = Path("src/data/cache/all/T32_benign") / split
            if not np.array_equal(ids, json.loads((ref / "ids.json").read_text())):
                raise ValueError("Mismatched query IDs " + split)
            np.testing.assert_array_equal(lengths, np.load(ref / "mask.npy").sum(1))
            return {k: data[k] for k in SCORES}

    def bank(self, encoder, split):
        with np.load(io.BytesIO(self.read(encoder + "_" + split + ".npz"))) as data:
            return {k: data[k] for k in ("clean", "mixed")}


class Mix10Metrics:
    """Use a strict threshold and never split ties at the FPR boundary."""

    @staticmethod
    def metrics(benign, attack):
        scores = np.r_[benign, attack]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        labels = np.arange(len(scores)) >= len(benign)
        values = dict(auroc=roc_auc_score(labels, scores), ap=average_precision_score(labels, scores))
        ordered = np.sort(benign)[::-1]
        for key, per_mille in (("01", 1), ("1", 10), ("5", 50)):
            threshold = ordered[len(benign) * per_mille // 1000]
            values["recall_" + key] = np.mean(attack > threshold)
            values["fpr_" + key] = np.mean(benign > threshold)
        return values

    def verify(self, mixture, seed, random):
        bundle = ScoreBundle(mixture, seed, random)
        benign = bundle.scores("test")
        with np.load(io.BytesIO(bundle.read("scores/val.npz"))) as val:
            thresholds = {k: np.sort(val[k])[::-1] for k in SCORES}
        rows, diagnostics = [], []
        for attack in ATTACKS:
            split = "test_" + attack
            cases = bundle.scores(split)
            report = bundle.summary["metrics"][split]["window"]
            for key in SCORES:
                values = self.metrics(benign[key], cases[key])
                ordered = thresholds[key]
                if not np.isfinite(ordered).all():
                    raise ValueError("Nonfinite validation scores")
                for suffix, rate in (("01", 1), ("1", 10), ("5", 50)):
                    threshold = ordered[len(ordered) * rate // 1000]
                    values["val_threshold_" + suffix] = threshold
                    values["val_recall_" + suffix] = np.mean(cases[key] > threshold)
                    values["val_fpr_" + suffix] = np.mean(benign[key] > threshold)
                original = report[key]["all"]
                np.testing.assert_allclose(
                    [values["auroc"], values["ap"]], [original["auroc"], original["pr_auc"]], rtol=0, atol=1e-10
                )
                rows.append(
                    dict(training=mixture or "clean", attack=attack, seed=seed, random=random, score=key, **values)
                )
            if mixture == attack and not random and seed:
                for encoder in ("clean", "mixed"):
                    b, c = bundle.bank(encoder, "test"), bundle.bank(encoder, split)
                    for bank in ("clean", "mixed"):
                        diagnostics.append(
                            dict(attack=attack, seed=seed, encoder=encoder, bank=bank, **self.metrics(b[bank], c[bank]))
                        )
        return rows, diagnostics

    def export(self, dest):
        rows, controls = [], []
        for s in range(3):
            for a in (None, *ATTACKS):
                for rand in (False, True):
                    values, checks = self.verify(a, s, rand)
                    rows.extend(values)
                    controls.extend(checks)
                    print(a, s, rand, "checked", flush=True)
        scores = pd.DataFrame(rows)
        diagnostic = pd.DataFrame(controls)
        keys = ["seed", "attack", "score", "random"]
        clean = scores[scores.training == "clean"].set_index(keys)
        mixed = scores[scores.training == scores.attack].set_index(keys)
        mixed["delta_auroc"] = mixed.auroc - clean.auroc
        if len(mixed) != 120 or mixed.delta_auroc.isna().any() or len(diagnostic) != 32:
            raise ValueError("Incomplete paired results")
        paired = mixed.reset_index()
        summary = paired.groupby(["attack", "score", "random"])[
            ["auroc", "delta_auroc", "ap", "recall_01", "recall_1", "recall_5"]
        ].agg(["mean", "std"])
        summary.columns = ["_".join(pair) for pair in summary.columns]
        dest.mkdir(exist_ok=True, parents=True)
        scores.to_csv(dest / "windows.csv", index=False)
        summary.reset_index().to_csv(dest / "paired.csv", index=False)
        paired[paired.seed > 0].groupby(["attack", "score", "random"])[
            ["auroc", "delta_auroc", "ap", "recall_01", "recall_1", "recall_5"]
        ].mean().reset_index().to_csv(dest / "regenerated.csv", index=False)
        diagnostic.to_csv(dest / "bank.csv", index=False)


if __name__ == "__main__":
    Mix10Metrics().export(Path(__file__).with_name("mix10_evaluation"))
