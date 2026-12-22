"""Pack normalized real rows with unchanged T32 assignments for paired controls."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/cache")
WORK = Path("src/runs/paired_controls")
PARTS = ("train", "val", "test")
ATTACKS = ("gridsybil", "datareplay", "dosrandom", "dosdisruptive")


def load(name, key):
    return np.load(ROOT / name / (key + ".npy"), mmap_mode="r")


def pack():
    """Check sender membership, contiguous crops, order and prefix masks."""
    manifest = Path("src/data/encoder_input/all/T32_benign/metadata.json")
    folds = json.loads(manifest.read_text())["split"]["vehicle_ids"]
    report = {"manifest": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    arrays = {}
    for fold in PARTS:
        for other in PARTS:
            if fold != other:
                assert set(folds[fold]).isdisjoint(folds[other])
        for kind in ("benign",) + (ATTACKS if fold == "test" else ATTACKS[:1]):
            name = fold + "_" + kind
            vehicles = set(load(name, "vehicle_key"))
            assert vehicles <= set(folds[fold]), (name, len(vehicles - set(folds[fold])))
            n, idx, mask, ids = [load(name, key) for key in
                                 ("n_messages", "link_window_index", "mask", "window_id")]
            assert (n > 0).all() and np.array_equal(mask, np.arange(32) < n[:, None])
            links = np.flatnonzero(idx == 0)
            assert links[0] == 0 and (n[:-1][idx[1:] > 0] == 32).all()
            previous = None
            for wid, i in zip(ids, idx):
                link, number = wid.rsplit(b"#", 1)
                assert int(number) == i and (i == 0 or (link == previous and i == last + 1))
                previous, last = link, i
            x = load(name, "x")[mask.astype(bool)]
            assert np.isfinite(x).all()
            arrays.update({name: x, name + "_n": n, name + "_links": links})
            report[name] = dict(windows=len(n), links=len(links), vehicles=len(vehicles),
                                rows=len(x), order=hashlib.sha256(ids).hexdigest())
            print(name, len(n), len(links), flush=True)
    for seed in range(3):
        path = Path(f"src/runs/evaluation/all/T32_benign/model-t32b-seed{seed}")
        bank = np.load(path / "fit/knn_bank_rows.npy")
        assert len(np.unique(bank)) == len(bank) == 200000
        assert bank.min() >= 0 and bank.max() < len(arrays["train_benign_n"])
        arrays[f"bank{seed}"] = bank
    (WORK / "population.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(WORK / "paired.npz", **arrays)


if __name__ == "__main__":
    pack()
