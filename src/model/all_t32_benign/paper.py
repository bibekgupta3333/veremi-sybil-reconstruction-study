"""Local T32 experiments. Run from the release root."""
import argparse
import dataclasses
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .timesnet import evaluate as ev
from .timesnet import train


def settings(seed, attack, device, random=False):
    pool = "T32_mix10_" + attack if attack else "T32_benign"
    name = (f"model-t32m10-{attack}" if attack else "model-t32b") + f"-seed{seed}"
    return ev.EvalSettings(
        run_dir=f"src/runs/pretraining/all/{pool}/{name}",
        data_dir=f"src/data/encoder_input/all/{pool}",
        cache_dir=f"src/data/cache/all/{pool}",
        out_dir=f"src/runs/evaluation/all/{pool}/{name}" + ("-random-init" if random else ""),
        seed=seed,
        device=device,
        random_init=random,
        val_attack_codes=(ev.ATTACK_CODES["test_" + attack],) if attack else (),
    )


class GpuCosine:
    """Use the existing bank selection and validate GPU search against CPU search."""

    @staticmethod
    def install(scoring):
        original = scoring.KNNScorer.score

        def search(scorer, z, chunk=512):
            bank = torch.from_numpy(scorer.bank).cuda()
            parts = []
            for start in range(0, len(z), chunk):
                query = torch.from_numpy(scorer._unit(z[start : start + chunk])).cuda()
                parts.append((query @ bank.T).topk(max(scorer.k_values), sorted=True).values.cpu().numpy())
            top = np.concatenate(parts).astype(np.float64)
            scores = {k: 1 - top[:, :k].mean(axis=1) for k in scorer.k_values}
            sample = np.linspace(0, len(z) - 1, 16, dtype=int)
            for k, expected in original(scorer, z[sample]).items():
                np.testing.assert_allclose(scores[k][sample], expected, atol=2e-6, rtol=0)
            return scores

        torch.backends.cuda.matmul.allow_tf32 = False
        scoring.KNNScorer.score = search


def benign_rows(clean_ids, mixed_ids):
    """Recover the clean pool in its original order before seeded sampling."""
    index = {key: i for i, key in enumerate(mixed_ids)}
    if len(index) != len(mixed_ids) or len(set(clean_ids)) != len(clean_ids):
        raise ValueError("Duplicate training IDs")
    return np.asarray([index[key] for key in clean_ids])


def compare(mixed, attack):
    """Cross two checkpoints and two training banks on the same Mix10 test inputs."""
    clean = settings(mixed.seed, None, mixed.device)
    access = ev.DataAccess.from_package()
    original = Path(mixed.out_dir)
    output = original / "banks"
    if output.exists():
        raise FileExistsError(output)
    benign = access.load(clean, "train", access.make_firewall()).ids
    if len(benign) != 502773:
        raise ValueError("Expected full clean training pool")
    output.mkdir()
    report = {"seed": mixed.seed, "attack": attack, "bank_size": mixed.max_bank, "k": 5,
              "env": ev.Provenance.environment(ev.pick_device(mixed.device)), "encoders": {}}
    for label, run in (("mixed", mixed), ("clean", clean)):
        ev.MetadataCheck(Path(run.data_dir), Path(run.run_dir), Path(run.cache_dir), ("train",)).run(False)
        # Decode mixed features using mixed metadata, then apply this checkpoint's scaling.
        evaluation = ev.Evaluation(dataclasses.replace(mixed, run_dir=run.run_dir), access)
        config, net, scale, info = evaluation._build()
        if config.seed != mixed.seed or info["min_train_rows"] != 1:
            raise ValueError("Expected matching seed and unfiltered training")
        device = evaluation.device
        scorer = ev.FrozenScorer(net.to(device), ev.ReconMasker(config), scale.to(device), mixed, device)
        firewall = access.make_firewall()

        def embed(split):
            x, mask, ids, complete = evaluation._load(split, firewall)
            if not complete:
                raise ValueError("Truncated split")
            return ids, scorer.run(split, x, mask, recon=False)["z"]

        ids, z = embed("train")
        if len(ids) != 558637:
            raise ValueError("Expected full mixed training pool")
        rows = benign_rows(benign, ids)
        banks = {key: ev.scoring.KNNScorer((5,), mixed.max_bank, mixed.seed).fit(features)
                 for key, features in (("clean", z[rows]), ("mixed", z))}
        del z, ids
        results = []
        for split in ("test", "test_" + attack):
            ids, queries = embed(split)
            scores = {key: bank.score(queries)[5] for key, bank in banks.items()}
            with np.load(original / "scores" / (split + ".npz")) as saved:
                np.testing.assert_array_equal(ids, saved["ids"])
                if label == "mixed":
                    np.testing.assert_allclose(scores["mixed"], saved["knn_k5"], atol=2e-6, rtol=0)
            np.savez_compressed(output / f"{label}_{split}.npz", ids=ids, **scores)
            results.append(scores)
        y = np.repeat([0, 1], [len(part["clean"]) for part in results])
        auc = {key: float(roc_auc_score(y, np.concatenate([part[key] for part in results]))) for key in banks}
        report["encoders"][label] = {"checkpoint": info["sha256"], "auroc": auc}
    (output / "summary.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "score", "banks"])
    parser.add_argument("--seed", type=int, required=True, choices=range(3))
    parser.add_argument("--attack", choices=[key[5:] for key in ev.ATTACK_CODES])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    s = settings(args.seed, args.attack, args.device)
    if args.action == "train":
        folder = Path(s.run_dir)
        train.main(["--device", s.device, "--seed", str(s.seed), "--no-resource-guard", "--max-hours", "72",
                    "--data-dir", s.data_dir, "--cache-dir", s.cache_dir, "--runs-dir", str(folder.parent),
                    "--run-id", folder.name])
        return
    if s.device == "cuda":
        GpuCosine.install(ev.scoring)
    if args.action == "banks":
        if not args.attack or not args.seed:
            parser.error("banks requires --attack and seed 1 or 2")
        compare(s, args.attack)
        return
    for random in (False, True):
        job = settings(args.seed, args.attack, args.device, random)
        report = ev.Evaluation(job, ev.DataAccess.from_package()).run()
        if report["metadata_check"]["problems"] or not report["events"]["labels_read_after_scores"]:
            raise ValueError("Evaluation audit failed")


if __name__ == "__main__":
    main()
