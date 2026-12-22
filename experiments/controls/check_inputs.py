"""Cross-check bank ordering and replay coverage against the T32 cache."""
import json
from pathlib import Path

import numpy as np

from prepare import PARTS, WORK, load


def check():
    """Validate each source window ID and counts of messages in each replay."""
    ids = load("train_benign", "window_id")
    i = 0
    for file in sorted(Path("src/data/encoder_input/all/T32_benign/train/b32").glob("*_info.json")):
        for record in json.loads(file.read_bytes())["windows"]:
            assert record["id"].encode() == ids[i]
            i += 1
    assert i == len(ids)
    with np.load(WORK / "replay.npz") as replay:
        for fold in PARTS:
            for kind in ("benign", "gridsybil"):
                name = fold + "_" + kind
                subset = np.char.startswith(load(name, "scenario").astype(str), "GridSybil")
                n = load(name, "n_messages")[subset]
                for mode in ("observable", "oracle"):
                    new = replay[mode + "_" + name + "_n"]
                    assert n.sum() == new.sum()
                    if mode == "oracle" or kind == "benign":
                        np.testing.assert_array_equal(np.sort(n), np.sort(new))
                print(name, len(n), n.sum())


if __name__ == "__main__":
    check()
