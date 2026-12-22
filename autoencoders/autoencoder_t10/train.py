"""Trains the unlabelled T = 10 autoencoder on every train window of all/T10_benign_grid (benign + GridSybil pooled).

Data: `src/data/encoder_input/all/T10_benign_grid/` (the all/T32_benign_grid split, 85 / 7.5 / 7.5 by vehicle key).
No label is read (feature shards only; the command line installs `LabelFileGuard` in this process and in every
decoding worker). The experiment is `autoencoders.autoencoder_t20.train.Experiment` (= the `autoencoders/autoencoder_t32` protocol)
with this package's config, trainer and parameter count; see that module for what is written. The test evaluation is
`autoencoders.autoencoder_t10.evaluate`.

Usage (repo root):
    python -m autoencoders.autoencoder_t10.train --seed 0
    python -m autoencoders.autoencoder_t10.train --seed 0 --resume
    python -m autoencoders.autoencoder_t10.train --seed 1 --epochs 2 --max-shards 1 --device cpu
"""

from __future__ import annotations

from autoencoders.autoencoder_t20 import train as t20
from autoencoders.autoencoder_t10.config import N_DOWN, N_FEATURES, SEQ_LEN, TOTAL_PARAMS, AutoencoderT10Config
from autoencoders.autoencoder_t10.trainer import Trainer

TRAINING_SPLITS = t20.TRAINING_SPLITS


class Experiment(t20.Experiment):
    """One run of the T = 10 package (see `autoencoders.autoencoder_t20.train.Experiment`)."""

    config_cls = AutoencoderT10Config
    trainer_cls = Trainer
    default_shape = (SEQ_LEN, N_DOWN, N_FEATURES, 16)
    total_params = TOTAL_PARAMS


def main(argv: list[str] | None = None) -> None:
    """Command line entry: installs the label-file guard for the whole process, then runs."""
    t20.main(argv, Experiment, __doc__.splitlines()[0])


if __name__ == "__main__":
    main()
