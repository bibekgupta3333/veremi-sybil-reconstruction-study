"""Reader for the all/T10_benign_grid encoder input: the `autoencoders/autoencoder_st_t32` reader, imported unchanged.

The T = 10 input has the T = 32 layout (`<split>/b10/part-XXXXX.json` + `_info.json`, same info fields, same split);
the reader globs `b*/part-?????.json` and takes the window length from the shards. The target `y` = `is_attack`
(Benign 0, GridSybil 1) is kept apart from the inputs (x, mask).
"""

from __future__ import annotations

from autoencoders.autoencoder_st_t32.data import INFO_FIELDS, SplitCache, WindowDataset, read_shard, track_id, vehicle_key

__all__ = ["INFO_FIELDS", "SplitCache", "WindowDataset", "read_shard", "track_id", "vehicle_key"]
