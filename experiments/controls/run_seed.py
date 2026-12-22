"""Run one paired control seed locally on CUDA without a cloud project."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from prepare import WORK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    seed = parser.parse_args().seed
    root = Path(__file__).resolve().parents[2]
    if Path.cwd() != root:
        parser.error("Run from the repository root")
    out = WORK / f"seed{seed}"
    if out.exists():
        parser.error(f"Refusing to replace {out}. Use a fresh run directory.")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        inputs = ("paired.npz", "replay.npz")
        for name in inputs:
            (folder / name).symlink_to((WORK / name).resolve(strict=True))
        env = dict(os.environ, PYTHONPATH=str(root))
        subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("worker.py").resolve()), str(seed)],
                       cwd=folder, env=env, check=True)
        for name in inputs:
            (folder / name).unlink()
        results = sorted(folder.glob("*.pt")) + [folder / n for n in ("projection.npy", "scores.npz", "run.json")]
        if len(results) != 16:
            raise RuntimeError("Incomplete worker output")
        receipt = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in results}
        (folder / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
        folder.rename(out)


if __name__ == "__main__":
    main()
