"""Final evaluation of a finished run on the test split of all/T10_benign_grid; writes `evaluation.json`.

`autoencoders.autoencoder_t20.evaluate` (= the `autoencoders/autoencoder_t32` procedure: score test first, write
`scores/test_*.npy`, only then open the labels) with this package's Trainer.

Usage (repo root):
    python -m autoencoders.autoencoder_t10.evaluate --run autoencoders/autoencoder_t10/runs/seed0
"""

from __future__ import annotations

from autoencoders.autoencoder_t20 import evaluate as t20
from autoencoders.autoencoder_t10.trainer import Trainer


class TestEvaluation(t20.TestEvaluation):
    """Scores the test split of a finished T = 10 run, then reads the labels and builds `evaluation.json`."""

    __test__ = False  # not a pytest class
    trainer_cls = Trainer


def main(argv: list[str] | None = None) -> None:
    t20.main(argv, TestEvaluation, "autoencoders/autoencoder_t10/runs/seed0", __doc__.splitlines()[0])


if __name__ == "__main__":
    main()
