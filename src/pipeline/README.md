# Receiver traces and paper windows

Run from the release root with Python 3.12 on Linux (multiprocessing uses fork). Use the shared environment with NumPy, pandas, scikit-learn and Matplotlib. No notebook kernel is required. Leave assertions enabled.

Mount private storage at `src/data` and `src/runs`. Place the extracted VeReMi-Extension receiver traces (Kamel et al., 2020) read-only at
`src/data/VeReMi-Dataset/<family>_<period>/VeReMi_*/traceJSON-*.json`.
Include only DataReplaySybil, DoSDisruptiveSybil, DoSRandomSybil and GridSybil, each for 0709 and 1416. Keep original run and trace names. Start with empty output directories. The full build requires substantial disk space and memory. Run stages sequentially.

## Minimum build for simple baselines

```sh
set -e
export MPLBACKEND=Agg
python src/pipeline/input_representation.py
python src/pipeline/all/encoder_input_T32_benign.py
python src/pipeline/all/encoder_input_T5_benign.py
```

The first stage creates receiver links and an index in `src/data/prepared_data`. The window builders create metadata and feature shards with matching information files in `src/data/encoder_input`. Preserve sender assignments, masks and window IDs. Physical sender identity is used offline. Keep information files separate from model features. Continue with [simple baselines](../baselines/README.md).

## Remaining paper inputs

After the minimum build, run the following from the same root. The short-window benign sets support one-class training. The benign_grid sets include GridSybil. Each Mix10 set uses the clean T32 split and one attack family.

```sh
set -e
export MPLBACKEND=Agg
for t in 10 20; do
  python "src/pipeline/all/encoder_input_T${t}_benign.py"
done
for t in 5 10 20 32; do
  python "src/pipeline/all/encoder_input_T${t}_benign_grid.py"
done
for attack in gridsybil datareplay dosrandom dosdisruptive; do
  ATTACK="$attack" python src/pipeline/all/encoder_input_T32_mix10.py
done
for name in T64 T48 T48_tvt T48_benign; do
  python "src/pipeline/benign_gridsybil/encoder_input_${name}.py"
done
```

T64 and T48 are mixed train/test inputs. Use the downstream training code for any further partitioning or benign filtering. T48_tvt supplies the supervised train/validation/test input. T48_benign reads its metadata for a normalization comparison. Use fresh private mounts for independent rebuilds to avoid mixing old shards or caches.
