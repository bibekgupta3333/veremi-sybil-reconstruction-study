"""Per-window F2MD plausibility scores, joined from per-message flags of the repo's F2MD reproduction.

The headline detector (variant `catch`: CaTCh checks + ThresholdApp θ = 0.28125) is re-run here, unchanged, on
every raw receiver file (read only) and its per-message decision (`Decision.flagged`) is joined to the
prepared links by (sender pseudonym, sender, message id, rcv_time rounded to 1e-4 s). A window = link rows
[k T, k T + n) of `src/data/prepared_data/<receiver_file>` (the encoder-input crop rule). Per window it stores n,
the number of flagged messages, unmatched rows and the first row's claimed position (to check the join against the
window's own x). Only windows whose id is in a val / test split of the inputs are kept. Detector scores do not use attack labels.

Run from the repo root after `windows.py` has cached the inputs:
    python src/baselines/f2md_windows.py
Writes `scores/T<T>/f2md.npz` for T = 32 and 5.
"""

from __future__ import annotations

import glob
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from windows import EVAL_SPLITS, REPO, WindowStore, safe_dir  # noqa: E402

sys.path.insert(0, str(REPO))
from src.baselines.plausibility.config import HEADLINE_VARIANT, VARIANTS  # noqa: E402
from src.baselines.plausibility.detector import ThresholdDetector  # noqa: E402
from src.baselines.plausibility.parser import RunIndex, TraceReader  # noqa: E402

PREPARED = REPO / "src" / "data" / "prepared_data"
RAW = REPO / "src" / "data" / "VeReMi-Dataset"
WINDOWS = (32, 5)
SCORES_DIR = HERE.parents[1] / "src/runs/baselines/simple_baselines/scores"

_NEEDED: dict[int, set[str]] = {}
_INDEX: dict[str, RunIndex] = {}
_DETECTOR: ThresholdDetector | None = None


def _init(needed: dict[int, set[str]]) -> None:
    global _NEEDED, _DETECTOR
    _NEEDED = needed
    _DETECTOR = ThresholdDetector(VARIANTS[HEADLINE_VARIANT])


class ReceiverJoin:
    """Runs the detector on one raw receiver file and returns the per-window rows of its prepared links."""

    def __init__(self, rel: str) -> None:
        self.rel = rel

    def __call__(self) -> dict:
        raw_path = RAW / self.rel
        run_dir = str(raw_path.parent)
        if run_dir not in _INDEX:
            _INDEX[run_dir] = RunIndex.scan(raw_path.parent)
        stream = TraceReader(_INDEX[run_dir]).read(raw_path)
        flagged = _DETECTOR.detect(stream).flagged
        lookup = {}
        for i in range(len(stream)):
            key = (int(stream.pseudo[i]), int(stream.sender[i]), int(stream.message_id[i]), round(float(stream.rcv_time[i]), 4))
            lookup[key] = bool(flagged[i])
        prep = json.load(open(PREPARED / self.rel))
        out = {t: [] for t in WINDOWS}
        rows_total = rows_unmatched = 0
        for link in prep["links"]:
            p, s = int(link["sender_pseudo"]), int(link["sender"])
            keys = [(p, s, int(m), round(float(t), 4)) for m, t in zip(link["message_id"], link["rcv_time"])]
            flags = np.asarray([lookup.get(k, False) for k in keys], bool)
            missing = np.asarray([k not in lookup for k in keys], bool)
            rows_total += len(keys)
            rows_unmatched += int(missing.sum())
            for t in WINDOWS:
                for k in range((len(keys) + t - 1) // t):
                    wid = f"{self.rel}#{link['sender_pseudo']}-{link['sender']}#{k}"
                    if wid not in _NEEDED[t]:
                        continue
                    sl = slice(k * t, (k + 1) * t)
                    first = link["x"][k * t]
                    out[t].append((wid, len(flags[sl]), int(flags[sl].sum()), int(missing[sl].sum()), float(first[0]), float(first[1])))
        return {"windows": out, "rows": rows_total, "unmatched": rows_unmatched, "messages": len(stream)}


def _job(rel: str) -> dict:
    return ReceiverJoin(rel)()


def main() -> None:
    t0 = time.time()
    needed = {}
    for t in WINDOWS:
        store = WindowStore(t)
        needed[t] = set()
        for split in EVAL_SPLITS:
            needed[t].update(store.load(split).ids.tolist())
        print(f"T{t}: {len(needed[t])} windows needed", flush=True)
    files = sorted(str(Path(p).relative_to(PREPARED)) for p in glob.glob(str(PREPARED / "*" / "*" / "traceJSON-*.json")))
    print(f"{len(files)} receiver files", flush=True)
    rows = {t: [] for t in WINDOWS}
    tot = {"rows": 0, "unmatched": 0, "messages": 0}
    with Pool(10, initializer=_init, initargs=(needed,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_job, files, chunksize=8), 1):
            for t in WINDOWS:
                rows[t].extend(res["windows"][t])
            for k in tot:
                tot[k] += res[k]
            if i % 2000 == 0:
                print(f"  {i}/{len(files)} files ({time.time() - t0:.0f}s)", flush=True)
    for t in WINDOWS:
        r = rows[t]
        ids = np.asarray([a[0] for a in r])
        if len(set(ids.tolist())) != len(ids) or set(ids.tolist()) != needed[t]:
            raise ValueError(f"T{t}: joined windows {len(ids)} != needed {len(needed[t])}")
        safe_dir(SCORES_DIR / f"T{t}")
        np.savez_compressed(
            SCORES_DIR / f"T{t}" / "f2md.npz",
            ids=ids,
            n=np.asarray([a[1] for a in r], np.int32),
            n_flagged=np.asarray([a[2] for a in r], np.int32),
            n_unmatched=np.asarray([a[3] for a in r], np.int32),
            first_claimed_pos=np.asarray([[a[4], a[5]] for a in r], np.float64),
        )
    meta = {"variant": HEADLINE_VARIANT, "config": VARIANTS[HEADLINE_VARIANT].to_dict(), "receiver_files": len(files), **tot, "seconds": round(time.time() - t0, 1)}
    (SCORES_DIR / "f2md_provenance.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    main()
