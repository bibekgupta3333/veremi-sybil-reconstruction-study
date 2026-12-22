"""Rebuild paired GridSybil replays from per-message receiver observations."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare import PARTS, WORK, load


class Replay:
    """Rewindow each isolated partition, reversing no vehicle assignments."""

    def __init__(self):
        self.groups = defaultdict(dict)
        self.counts = Counter()
        self.rows = defaultdict(list)
        self.sizes = defaultdict(list)

    def index(self):
        for fold in PARTS:
            for label, kind in enumerate(("benign", "gridsybil")):
                name = fold + "_" + kind
                ids = load(name, "window_id")
                n = load(name, "n_messages")
                links = np.flatnonzero(load(name, "link_window_index") == 0)
                for wid, size in zip(ids[links], np.add.reduceat(n, links)):
                    file, key, _ = wid.decode().split("#")
                    if file.startswith("GridSybil_"):
                        assert key not in self.groups[file]
                        self.groups[file][key] = fold, label, size

    def emit(self, mode, fold, group):
        labels = {label for label, link in group}
        self.counts[mode + "_" + fold + "_mixed_labels"] += int(len(labels) > 1)
        # Refuse ambiguous ground truth instead of splitting by hidden sender.
        assert len(labels) == 1
        key = mode + "_" + fold + ("_gridsybil" if labels.pop() else "_benign")
        events = [(t, mid, row[:12]) for _, link in group for t, mid, row in
                  zip(link["rcv_time"], link["message_id"], link["x"], strict=True)]
        events.sort(key=lambda event: event[:2])
        previous = None
        for t, _, row in events:
            gap = np.nan if previous is None else np.log(max(t - previous, 0.001))
            self.rows[key].append(row + [gap])
            previous = t
        self.sizes[key].extend(min(32, len(events) - i) for i in range(0, len(events), 32))

    def build(self):
        self.index()
        for file, lookup in sorted(self.groups.items()):
            records = json.loads((Path("src/data/prepared_data") / file).read_bytes())
            groups = defaultdict(list)
            folds = defaultdict(set)
            for link in records["links"]:
                pseudo = link["sender_pseudo"]
                key = f"{pseudo}-{link['sender']}"
                if key not in lookup:
                    self.counts["outside_cohort_links"] += 1
                    continue
                fold, label, size = lookup.pop(key)
                assert len(link["x"]) == size
                folds[pseudo].add(fold)
                groups[fold, pseudo].append((label, link))
                self.emit("oracle", fold, [(label, link)])
            assert not lookup
            self.counts["cross_fold_keys"] += sum(len(value) > 1 for value in folds.values())
            for (fold, _), group in groups.items():
                self.counts[fold + "_merged_keys"] += int(len(group) > 1)
                self.emit("observable", fold, group)
        arrays = {}
        for key in list(self.rows):
            arrays[key] = np.array(self.rows.pop(key), dtype="f")
            arrays[key + "_n"] = np.array(self.sizes[key], dtype="i")
            assert len(arrays[key]) == arrays[key + "_n"].sum()
            self.counts[key] = len(self.sizes[key])
        for fold in PARTS:
            for kind in ("benign", "gridsybil"):
                suffix = "_" + fold + "_" + kind
                assert len(arrays["oracle" + suffix]) == len(arrays["observable" + suffix])
        report = dict(self.counts)
        for mode in ("oracle", "observable"):
            train = np.concatenate([arrays[mode + "_train_" + k] for k in ("benign", "gridsybil")])
            mu = np.nanmean(train, axis=0, dtype=float)
            sd = np.nanstd(train.astype(float), axis=0)
            report[mode] = dict(mean=mu.tolist(), std=sd.tolist(), train_rows=len(train))
            for key, x in arrays.items():
                if key.startswith(mode) and x.ndim == 2:
                    assert np.isfinite(x[:, :12]).all()
                    x[:] = (x - mu) / sd
                    x[np.isnan(x[:, -1]), -1] = 0
                    assert np.isfinite(x).all()
        print(self.counts)
        (WORK / "replay.json").write_text(json.dumps(report, indent=2))
        np.savez_compressed(WORK / "replay.npz", **arrays)


if __name__ == "__main__":
    Replay().build()
