from __future__ import annotations

import dataclasses
import gzip
import json
import multiprocessing
import os
import pathlib
import platform
import re
import shutil
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

# Run from the repository root, so that every relative path resolves the same way every time.
assert pathlib.Path("src/pipeline").is_dir(), "Run from the release root"

_NOTEBOOK_START = time.perf_counter()

ATTACK = os.environ.get("ATTACK") or "gridsybil"  # "gridsybil" | "datareplay" | "dosrandom" | "dosdisruptive"
MIX_FRAC = 0.10  # attack share of the final train (and val) split
MIX_SEED = 0  # seed of the attack-window draw

# attack name -> (attack code, its two scenario folders)
MIX_ATTACKS: dict[str, tuple[int, tuple[str, str]]] = {
    "gridsybil": (16, ("GridSybil_0709", "GridSybil_1416")),
    "datareplay": (17, ("DataReplaySybil_0709", "DataReplaySybil_1416")),
    "dosrandom": (18, ("DoSRandomSybil_0709", "DoSRandomSybil_1416")),
    "dosdisruptive": (19, ("DoSDisruptiveSybil_0709", "DoSDisruptiveSybil_1416")),
}
if ATTACK not in MIX_ATTACKS:
    raise ValueError(f"ATTACK must be one of {sorted(MIX_ATTACKS)}, got {ATTACK!r}")

ALL_SCENARIOS: tuple[str, ...] = (
    "DataReplaySybil_0709",
    "DataReplaySybil_1416",
    "DoSDisruptiveSybil_0709",
    "DoSDisruptiveSybil_1416",
    "DoSRandomSybil_0709",
    "DoSRandomSybil_1416",
    "GridSybil_0709",
    "GridSybil_1416",
)


@dataclasses.dataclass(frozen=True)
class EncoderInputSettings:
    """Settings for building the mixed (benign + 10% of one attack) T = 32 encoder input over all scenario folders.

    Attributes:
        prepared_dir: Folder of prepared files plus `index.json` (read only here).
        out_dir: Where the shards go.
        allowed_out_root: The only folder the writer may write into.
        seq_len: Maximum messages per window (T); every window is padded to this length.
        crop_stride: Messages between two crop starts; equal to `seq_len` means no overlap.
        min_messages: Windows with fewer real messages are dropped (1 keeps every window).
        scenarios: Scenario folders to read.
        benign_code: Attack code of genuine senders; train / val / test keep only these.
        attack_splits: Attack code -> name of the evaluation split holding the attack windows of the test vehicles.
        test_frac: Share of vehicles per stratum that go to test (the first ones of the shuffled stratum).
        val_frac: Share of vehicles per stratum that go to val (the next ones).
        split_seed: Seed of the vehicle shuffle.
        short_below: Windows with fewer real rows than this are reported as very short (1–3 rows).
        shard_size: Windows per output shard.
        decimals: Decimals kept for every float written to disk.
        gzip_above_gb: Shards are gzipped (`.json.gz`) when the projected plain-JSON output exceeds this size.
        workers: Number of worker processes for reading.
        files_per_batch: Prepared files handed to the workers at a time (bounds memory).
        size_sample_files: Prepared files per scenario used to estimate the output size.
        disk_margin_gb: Free space that must remain after writing.
        overwrite: Whether an existing output folder may be replaced.
        mix_attack: The attack type mixed into train / val (a key of MIX_ATTACKS).
        mix_frac: Attack share of the final train and val splits.
        mix_seed: Seed of the attack-window draw.
        base_input: The benign-only input whose split and windows this one must reproduce (read only, checks).
    """

    prepared_dir: str = "src/data/prepared_data"
    out_dir: str = f"src/data/encoder_input/all/T32_mix10_{ATTACK}"
    allowed_out_root: str = "src/data/encoder_input/all"
    seq_len: int = 32
    crop_stride: int = 32
    min_messages: int = 1
    scenarios: tuple[str, ...] = ALL_SCENARIOS
    benign_code: int = 0
    attack_splits: tuple[tuple[int, str], ...] = (
        (16, "test_gridsybil"),
        (17, "test_datareplay"),
        (18, "test_dosrandom"),
        (19, "test_dosdisruptive"),
    )
    test_frac: float = 0.10
    val_frac: float = 0.10
    split_seed: int = 0
    short_below: int = 4
    shard_size: int = 10_000
    decimals: int = 4
    gzip_above_gb: float = 8.0  # keep plain JSON: the npy cache reads part-XXXXX.json only
    workers: int = 3
    files_per_batch: int = 512
    size_sample_files: int = 24
    disk_margin_gb: float = 5.0
    overwrite: bool = False
    mix_attack: str = ATTACK
    mix_frac: float = MIX_FRAC
    mix_seed: int = MIX_SEED
    base_input: str = "src/data/encoder_input/all/T32_benign"

    def __post_init__(self) -> None:
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.crop_stride != self.seq_len:
            raise ValueError("this script writes non-overlapping crops only (crop_stride == seq_len)")
        if not 1 <= self.min_messages <= self.seq_len:
            raise ValueError(f"min_messages must be in [1, seq_len], got {self.min_messages}")
        if not set(self.scenarios) <= set(ALL_SCENARIOS) or not self.scenarios:
            raise ValueError(f"unknown scenario folders in {self.scenarios}")
        if not 0.0 < self.test_frac < 1.0 or not 0.0 < self.val_frac < 1.0 or self.test_frac + self.val_frac >= 1.0:
            raise ValueError(
                f"need 0 < test_frac, val_frac and test_frac + val_frac < 1, got {self.test_frac}, {self.val_frac}"
            )
        if self.benign_code in dict(self.attack_splits):
            raise ValueError("benign_code must not be an attack code")
        if self.workers < 1 or self.shard_size < 1 or self.files_per_batch < 1:
            raise ValueError("workers, shard_size and files_per_batch must be >= 1")
        if self.mix_attack not in MIX_ATTACKS:
            raise ValueError(f"unknown mix_attack {self.mix_attack!r}")
        if not 0.0 < self.mix_frac < 0.5:
            raise ValueError(f"mix_frac must be in (0, 0.5), got {self.mix_frac}")
        if self.mix_code not in dict(self.attack_splits):
            raise ValueError("the mixed attack must be one of the attack evaluation codes")
        out = pathlib.Path(self.out_dir).resolve()
        if out.is_relative_to(pathlib.Path("src/data/VeReMi-Dataset").resolve()):
            raise ValueError("out_dir must not be inside the raw trace directory")
        if not out.is_relative_to(pathlib.Path(self.allowed_out_root).resolve()):
            raise ValueError(f"out_dir {out} is outside the allowed folder {self.allowed_out_root}")

    @property
    def mix_code(self) -> int:
        """Attack code of the mixed attack type."""
        return MIX_ATTACKS[self.mix_attack][0]

    @property
    def mix_scenarios(self) -> tuple[str, ...]:
        """The two scenario folders of the mixed attack type."""
        return MIX_ATTACKS[self.mix_attack][1]

    @property
    def mix_splits(self) -> tuple[str, ...]:
        """The splits that receive attack windows."""
        return ("train", "val")

    @property
    def vehicle_splits(self) -> tuple[str, ...]:
        """The benign splits, which are also the vehicle splits."""
        return ("train", "val", "test")

    @property
    def all_splits(self) -> tuple[str, ...]:
        """Every output split: the benign ones, then the attack evaluation splits."""
        return (*self.vehicle_splits, *(name for _, name in self.attack_splits))


class DiskGuard:
    """Refuses to write when the projected output would leave less than a safety margin of free space."""

    def __init__(self, folder: str | pathlib.Path, margin_gb: float) -> None:
        """Stores the folder whose disk is checked.

        Args:
            folder: Any folder on the target disk (its nearest existing parent is used).
            margin_gb: Free space, in GB, that must remain after writing.
        """
        self.folder = pathlib.Path(folder).resolve()
        self.margin_bytes = int(margin_gb * 1e9)

    def free_bytes(self) -> int:
        """Free bytes on the disk that holds the folder."""
        existing = next(p for p in [self.folder, *self.folder.parents] if p.exists())
        return shutil.disk_usage(existing).free

    def allowance(self) -> int:
        """Bytes that may be written: free space minus the margin."""
        return self.free_bytes() - self.margin_bytes

    def check(self, projected_bytes: float, already_there: int = 0) -> None:
        """Raises if the projected output does not fit.

        Args:
            projected_bytes: Projected size of the output.
            already_there: Bytes of an existing output that will be replaced (freed before writing).
        """
        allowance = self.allowance() + already_there
        if projected_bytes > allowance:
            raise RuntimeError(
                f"projected output {projected_bytes / 1e9:.2f} GB exceeds free space minus "
                f"{self.margin_bytes / 1e9:.0f} GB ({allowance / 1e9:.2f} GB); refusing to write"
            )


def folder_bytes(folder: pathlib.Path) -> int:
    """Total size of the files under a folder (0 if it does not exist)."""
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.exists() else 0


SETTINGS = EncoderInputSettings()
FEATURE_NAMES: tuple[str, ...] = (
    "claimed_pos_x",
    "claimed_pos_y",
    "rx_pos_x",
    "rx_pos_y",
    "claimed_vel_x",
    "claimed_vel_y",
    "rx_vel_x",
    "rx_vel_y",
    "claimed_acl_x",
    "claimed_acl_y",
    "range",
    "bearing",
    "log_dtau",
)
N_FEATURES = len(FEATURE_NAMES)
LOG_DTAU_COL = FEATURE_NAMES.index("log_dtau")
GUARD = DiskGuard(SETTINGS.out_dir, SETTINGS.disk_margin_gb)
print(SETTINGS)
print(
    f"mixing {SETTINGS.mix_attack} (code {SETTINGS.mix_code}, folders {SETTINGS.mix_scenarios}) at "
    f"{SETTINGS.mix_frac:.0%} of train / val, seed {SETTINGS.mix_seed} -> {SETTINGS.out_dir}"
)
print(f"Takeaway: {GUARD.free_bytes() / 1e9:.1f} GB free; the output may use at most {GUARD.allowance() / 1e9:.1f} GB.")

def group_of(scenario: str) -> str:
    """Returns the time-window group of a scenario folder, e.g. 'GridSybil_0709' -> '0709'."""
    return scenario.rsplit("_", 1)[1]


def family_of(scenario: str) -> str:
    """Returns the attack family of a scenario folder, e.g. 'GridSybil_0709' -> 'GridSybil'."""
    return scenario.rsplit("_", 1)[0]


def vehicle_key(scenario: str, vehicle: int) -> str:
    """The physical-vehicle key of the T24 script: '<group>:<vehicle>'."""
    return f"{group_of(scenario)}:{vehicle}"


TRACE_NAME = re.compile(r"^traceJSON-(\d+)-(\d+)-A(\d+)-")


class IndexBook:
    """Sender labels and per-scenario totals, read from `index.json`.

    Attributes:
        labels: Scenario folder -> {vehicle id -> attack code}.
        class_names: Attack code -> class name.
        counts: Scenario folder -> class name -> {links, messages, ...} as recorded by the input representation.
        normalisation_mean: Mean recorded in the index (a numerical shift and the size-estimate stand-in only).
        normalisation_std: Standard deviation recorded in the index (size estimate only).
        source: Path and provenance of the index file.
    """

    def __init__(self, index_path: pathlib.Path) -> None:
        """Loads the index.

        Args:
            index_path: Path to `index.json`.
        """
        index = json.loads(index_path.read_text())
        if list(index["features"]) != list(FEATURE_NAMES):
            raise ValueError(f"feature order in {index_path} differs from FEATURE_NAMES")
        self.labels: dict[str, dict[int, int]] = {
            scenario: {int(vehicle): int(code) for vehicle, code in codes.items()}
            for scenario, codes in index["labels"].items()
        }
        self.class_names: dict[int, str] = {int(code): name for code, name in index["class_names"].items()}
        self.counts: dict[str, dict[str, dict[str, int]]] = index["counts"]
        self.normalisation_mean = np.asarray(index["normalisation"]["mean"], dtype=np.float64)
        self.normalisation_std = np.asarray(index["normalisation"]["std"], dtype=np.float64)
        self.source = {"path": str(index_path), "provenance": index.get("provenance", {})}

    def label(self, scenario: str, sender: int) -> int:
        """Returns the sender's attack code, or -1 if it is not known."""
        return self.labels.get(scenario, {}).get(sender, -1)

    def name(self, code: int) -> str:
        """Class name of an attack code."""
        return self.class_names.get(code, str(code))


class VehicleSplit:
    """The 80 / 10 / 10 train / val / test split by physical vehicle, stratified by (group, class of the vehicle).

    Attributes:
        split_of: Vehicle key -> "train", "val" or "test".
        class_of: Vehicle key -> class (its attack codes over the families, e.g. "Benign").
        report: Rule, per-stratum counts and totals.
    """

    def __init__(self, index: IndexBook, settings: EncoderInputSettings) -> None:
        """Builds the split.

        Args:
            index: Labels lookup.
            settings: The script settings.
        """
        s = settings
        codes: dict[str, set[int]] = {}
        for scenario in s.scenarios:
            for vehicle, code in index.labels.get(scenario, {}).items():
                codes.setdefault(vehicle_key(scenario, vehicle), set()).add(code)
        self.class_of: dict[str, str] = {key: self.class_name(index, c) for key, c in codes.items()}
        strata: dict[tuple[str, str], list[str]] = {}
        for key, name in self.class_of.items():
            strata.setdefault((key.split(":")[0], name), []).append(key)
        rng = np.random.default_rng(s.split_seed)
        self.split_of: dict[str, str] = {}
        per_stratum = {}
        for (group, name), keys in sorted(strata.items()):
            ordered = sorted(keys)
            rng.shuffle(ordered)
            n_test = max(1, int(round(s.test_frac * len(ordered))))
            n_val = max(1, int(round(s.val_frac * len(ordered))))
            if n_test + n_val >= len(ordered):
                raise ValueError(f"stratum {group}/{name} has {len(ordered)} vehicles: no train vehicle left")
            for k, key in enumerate(ordered):
                if key in self.split_of:
                    raise ValueError(f"vehicle {key} is in two strata")  # RULE 3
                self.split_of[key] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
            per_stratum[f"{group}/{name}"] = {
                "train": len(ordered) - n_test - n_val,
                "val": n_val,
                "test": n_test,
                "total": len(ordered),
            }
        self.report = {
            "key": "<group>:<sender vehicle> (the T24 script's key): one split per key across all 4 families",
            "class_of_vehicle": "the set of known attack codes the key carries over the 4 families (-1 ignored)",
            "rule": (
                f"strata = (group, class of the vehicle), sorted; sorted keys shuffled by one numpy default_rng("
                f"{s.split_seed}) drawn stratum after stratum; test = first max(1, round({s.test_frac} n)), val = next "
                f"max(1, round({s.val_frac} n)), train = rest (the T48_tvt rule)"
            ),
            "per_stratum": per_stratum,
            "vehicles": {split: sum(v == split for v in self.split_of.values()) for split in s.vehicle_splits},
            "vehicle_ids": {
                split: sorted(k for k, v in self.split_of.items() if v == split) for split in s.vehicle_splits
            },
            "f1_note": (
                "the 4 families of a group replay the same benign traffic; one key = one split across them, so "
                "near-copies of a benign window in other families stay in its split (except F14 below)"
            ),
            "f14_limitation": (
                "GridSybil_0709 is a separate re-simulation of the 0709 traffic with different vehicle ids: a key "
                "shared with another 0709 family is not the same car, and GridSybil_0709 near-copies of cars of the "
                "other 0709 families can straddle splits (2.5-5.9% of test benign identities within 1 m in the T24 "
                "split). Not measured or fixed here; the 1416 group is not affected."
            ),
        }

    @staticmethod
    def class_name(index: IndexBook, codes: set[int]) -> str:
        """Class of a vehicle from its codes over the families: 'Benign', an attack name, or attack names joined."""
        known = sorted(c for c in codes if c != -1)
        if not known:
            return "Unknown"
        return "+".join(index.name(c) for c in known)

    def split(self, scenario: str, sender: int) -> str | None:
        """Returns the sender vehicle's split, or None if the vehicle has no split."""
        return self.split_of.get(vehicle_key(scenario, sender))


class AttackerRegistry:
    """Physical vehicles that are attackers anywhere in a scenario folder.

    Attributes:
        from_index: Scenario folder -> attacker vehicle ids from the `index.json` labels.
        from_files: Scenario folder -> attacker vehicle ids from the attack code in their own trace file name.
        file_code: (scenario folder, vehicle) -> the attack code in its own trace file name.
    """

    def __init__(self, index: IndexBook, settings: EncoderInputSettings) -> None:
        """Builds both attacker lists.

        Args:
            index: Labels lookup.
            settings: The script settings.

        Raises:
            ValueError: If a vehicle has two trace files in one scenario folder (the grouping would be ambiguous).
        """
        root = pathlib.Path(settings.prepared_dir)
        self.from_index: dict[str, set[int]] = {
            scenario: {v for v, c in index.labels.get(scenario, {}).items() if c not in (-1, settings.benign_code)}
            for scenario in settings.scenarios
        }
        self.from_files: dict[str, set[int]] = {scenario: set() for scenario in settings.scenarios}
        self.file_code: dict[tuple[str, int], int] = {}
        for scenario in settings.scenarios:
            for path in sorted((root / scenario).glob("*/traceJSON-*.json")):
                match = TRACE_NAME.match(path.name)
                if match is None:
                    raise ValueError(f"unexpected trace file name {path}")
                vehicle, code = int(match.group(1)), int(match.group(3))
                if (scenario, vehicle) in self.file_code:
                    raise ValueError(f"vehicle {vehicle} has two trace files in {scenario}")
                self.file_code[(scenario, vehicle)] = code
                if code != settings.benign_code:
                    self.from_files[scenario].add(vehicle)

    def is_attacker(self, scenario: str, vehicle: int) -> bool:
        """True if the vehicle is an attacker in the scenario folder by either source."""
        return vehicle in self.from_index.get(scenario, set()) or vehicle in self.from_files.get(scenario, set())

    def summary(self) -> dict[str, Any]:
        """Attacker counts per scenario folder and source, and where the sources disagree."""
        return {
            scenario: {
                "index_labels": len(self.from_index[scenario]),
                "trace_files": len(self.from_files[scenario]),
                "union": len(self.from_index[scenario] | self.from_files[scenario]),
                "only_in_index": len(self.from_index[scenario] - self.from_files[scenario]),
                "only_in_files": len(self.from_files[scenario] - self.from_index[scenario]),
            }
            for scenario in self.from_index
        }


INDEX = IndexBook(pathlib.Path(SETTINGS.prepared_dir) / "index.json")
SPLIT = VehicleSplit(INDEX, SETTINGS)
REGISTRY = AttackerRegistry(INDEX, SETTINGS)
_ids = SPLIT.report["vehicle_ids"]
assert sum(len(v) for v in _ids.values()) == len(SPLIT.split_of)  # RULE 3: every vehicle in exactly one split
assert not (set(_ids["train"]) & set(_ids["val"])) and not ((set(_ids["train"]) | set(_ids["val"])) & set(_ids["test"]))
_base_meta = json.loads((pathlib.Path(SETTINGS.base_input) / "metadata.json").read_text())
for _split in SETTINGS.vehicle_splits:  # RULE 3: the split must be T32_benign's, key by key
    assert _ids[_split] == sorted(_base_meta["split"]["vehicle_ids"][_split]), f"{_split} keys differ from T32_benign"
assert SPLIT.report["per_stratum"] == _base_meta["split"]["per_stratum"], "strata differ from T32_benign"
_strata = pd.DataFrame(SPLIT.report["per_stratum"]).T
_strata["val_share"] = (_strata["val"] / _strata["total"]).round(4)
_strata["test_share"] = (_strata["test"] / _strata["total"]).round(4)
print(_strata.to_string())
print("attacker vehicles:", json.dumps(REGISTRY.summary()))
print(
    f"Takeaway: {len(SPLIT.split_of):,} vehicle keys split {SPLIT.report['vehicles']} over {len(_strata)} strata; "
    "identical to the T32_benign split key by key (no RULE 3 change)."
)

class TrainNormaliser:
    """Per-feature mean / std from the real rows of the mixed train windows, built from streamed sums.

    The sums are taken around a fixed shift (the mean stored in `index.json`) only to keep the sum of squares
    numerically stable; the shift does not change the result.

    Attributes:
        features: Feature names, in column order.
        shift: Value subtracted before summing, shape (n_features,).
        mean: Per-feature train mean.
        std: Per-feature train standard deviation (1.0 for a constant feature).
        n_values: Per-feature number of train values used (missing log_dtau skipped).
    """

    def __init__(self, features: tuple[str, ...], shift: np.ndarray) -> None:
        self.features = list(features)
        self.shift = np.asarray(shift, dtype=np.float64)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.n_values: np.ndarray | None = None

    def fit_from_sums(self, count: np.ndarray, total: np.ndarray, total_sq: np.ndarray) -> TrainNormaliser:
        """Sets mean / std from per-feature count, sum and sum of squares of (value - shift)."""
        if np.any(count == 0):
            raise ValueError("a feature has no train values; cannot fit the normaliser")
        centred_mean = total / count
        variance = np.maximum(total_sq / count - centred_mean**2, 0.0)
        self.n_values = count.astype(np.int64)
        self.mean = self.shift + centred_mean
        std = np.sqrt(variance)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def fit_stand_in(self, mean: np.ndarray, std: np.ndarray) -> TrainNormaliser:
        """Uses given statistics (only for the size estimate, before the train statistics exist)."""
        self.mean, self.std, self.n_values = np.asarray(mean), np.asarray(std), np.zeros(len(self.features), int)
        return self

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Normalises real rows; a missing value (the first log_dtau of a link) becomes 0, the train mean."""
        if self.mean is None:
            raise RuntimeError("fit the normaliser first")
        return np.nan_to_num((x - self.mean) / self.std, nan=0.0)

    def to_dict(self) -> dict[str, Any]:
        """The statistics as plain JSON-ready values."""
        return {
            "features": self.features,
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "n_values": [int(v) for v in self.n_values],
            "fitted_on": (
                f"mixed train windows (benign + the sampled {SETTINGS.mix_attack} windows; the pipeline does not use "
                "labels here), real rows only (missing first log_dtau of a link skipped)"
            ),
            "applied_to": "every split, the attack evaluation splits included",
            "missing_log_dtau": "first message of each link has no previous message; stored as 0 (= train mean)",
            "padding": "padding rows are 0 in every feature; mask = 0 marks them",
        }


class LinkCropper:
    """Reads one prepared receiver file, routes its links to a split, and crops them into 32-row windows."""

    INFO_KEYS: tuple[str, ...] = (
        "family",
        "scenario",
        "run",
        "receiver_file",
        "receiver",
        "sender",
        "sender_pseudo",
        "link_window_index",
        "n_messages",
        "bucket",
        "label",
        "label_name",
        "is_attack",
    )

    def __init__(
        self,
        settings: EncoderInputSettings,
        index: IndexBook,
        split: VehicleSplit,
        registry: AttackerRegistry,
        normaliser: TrainNormaliser | None = None,
        route_all: bool = False,
        selected: frozenset[str] | None = None,
    ) -> None:
        """Stores collaborators.

        Args:
            settings: The script settings.
            index: Labels lookup.
            split: Vehicle split lookup.
            registry: Attacker vehicles.
            normaliser: Fitted normaliser; needed only by `windows_of_file`.
            route_all: Keep the attack windows of every vehicle (size estimate only; never for the output).
            selected: Window ids of the sampled attack windows of train / val (needed by `windows_of_file` and
                `selected_sums_file`); candidates outside it are not written.
        """
        self.settings = settings
        self.index = index
        self.split = split
        self.registry = registry
        self.normaliser = normaliser
        self.route_all = route_all
        self.selected = selected
        self.attack_split = dict(settings.attack_splits)
        self.root = pathlib.Path(settings.prepared_dir)

    def route(self, scenario: str, sender: int, code: int, n_messages: int) -> tuple[str | None, str]:
        """Returns (output split, drop reason); exactly one of them is empty."""
        vehicle_split = self.split.split(scenario, sender)
        if n_messages == 0:
            return None, "empty"
        if code == -1:
            return None, "unknown_label"
        if vehicle_split is None:
            return None, "no_split"
        if code == self.settings.benign_code:
            if self.registry.is_attacker(scenario, sender):
                return None, "benign_attacker_sender"
            return vehicle_split, ""
        if code in self.attack_split:
            if vehicle_split == "test" or self.route_all:
                return self.attack_split[code], ""
            if code == self.settings.mix_code and vehicle_split in self.settings.mix_splits:
                return vehicle_split, ""  # a candidate of the mixed attack (`pool` in `links`)
            return None, "attack_train_val"
        return None, "other_code"

    def links(self, path_str: str) -> Iterator[tuple[dict, dict[str, Any]]]:
        """Yields (file facts, link facts) for every link of a file, dropped ones flagged with a reason."""
        path = pathlib.Path(path_str)
        record = json.loads(path.read_text())
        scenario = record["run"].split("/", 1)[0]
        facts = {
            "scenario": scenario,
            "family": family_of(scenario),
            "run": record["run"],
            "receiver_file": str(path.relative_to(self.root)),
            "receiver": int(record["receiver"]),
            "receiver_attack_code": int(record["receiver_attack_code"]),
            "file_name_code": self.registry.file_code.get((scenario, int(record["receiver"])), -2),
        }
        for link in record["links"]:
            sender = int(link["sender"])
            x = np.array(link["x"], dtype=np.float64).reshape(-1, N_FEATURES)  # JSON null -> NaN
            code = self.index.label(scenario, sender)
            out_split, reason = self.route(scenario, sender, code, len(x))
            yield facts, {
                "sender": sender,
                "sender_pseudo": int(link["sender_pseudo"]),
                "x": x,
                "code": code,
                "split": out_split,
                "drop": reason,
                "pool": out_split in self.settings.mix_splits and code != self.settings.benign_code,
            }

    @staticmethod
    def window_id(facts: dict, link: dict, k: int) -> str:
        """The window id of the T32_benign script."""
        return f"{facts['receiver_file']}#{link['sender_pseudo']}-{link['sender']}#{k}"

    def count_file(self, path_str: str) -> dict[str, Any]:
        """Counts one file: windows by length, links, messages, vehicles, drops, train sums and quality tallies."""
        t = self.settings.seq_len
        shift = self.index.normalisation_mean
        out: dict[str, Any] = {
            "kept": {},
            "dropped": {},
            "seen": {},
            "train_count": np.zeros(N_FEATURES),
            "train_sum": np.zeros(N_FEATURES),
            "train_sum_sq": np.zeros(N_FEATURES),
            "nan_real_rows": np.zeros(N_FEATURES, dtype=np.int64),
            "nan_log_dtau_not_first": 0,
            "duplicate_links": 0,
            "receiver_code_mismatch": 0,
            "benign_with_attacker_receiver": 0,
            "candidates": [],
        }
        seen_links: set[tuple[int, int]] = set()
        first = True
        for facts, link in self.links(path_str):
            if first:
                out["receiver_code_mismatch"] += facts["receiver_attack_code"] != facts["file_name_code"]
                first = False
            x, n_messages = link["x"], len(link["x"])
            name = self.index.name(link["code"]) if link["code"] != -1 else "Unknown"
            if n_messages:
                seen = out["seen"].setdefault((facts["scenario"], name), [0, 0])
                seen[0] += 1
                seen[1] += n_messages
            vehicle = vehicle_key(facts["scenario"], link["sender"])
            n_windows = -(-n_messages // t)
            if link["drop"]:
                tally = out["dropped"].setdefault(
                    (facts["scenario"], name, link["drop"]),
                    {"links": 0, "messages": 0, "windows": 0, "vehicles": set()},
                )
                tally["links"] += 1
                tally["messages"] += n_messages
                tally["windows"] += n_windows
                tally["vehicles"].add(vehicle)
                continue
            link_key = (link["sender_pseudo"], link["sender"])
            out["duplicate_links"] += link_key in seen_links
            seen_links.add(link_key)
            if link["pool"]:  # mixed-attack candidate: ids only; counted after the draw
                missing = np.isnan(x)
                out["nan_real_rows"] += missing.sum(axis=0)
                out["nan_log_dtau_not_first"] += int(missing[1:, LOG_DTAU_COL].sum())
                for k, start in enumerate(range(0, n_messages, self.settings.crop_stride)):
                    n = min(t, n_messages - start)
                    out["candidates"].append(
                        (link["split"], self.window_id(facts, link, k), n, facts["scenario"], name, vehicle)
                    )
                continue
            key = (link["split"], facts["scenario"], name)
            entry = out["kept"].setdefault(
                key, {"hist": np.zeros(t + 1, dtype=np.int64), "links": 0, "messages": 0, "vehicles": set()}
            )
            entry["hist"][t] += n_messages // t
            if n_messages % t:
                entry["hist"][n_messages % t] += 1
            entry["links"] += 1
            entry["messages"] += n_messages
            entry["vehicles"].add(vehicle)
            missing = np.isnan(x)
            out["nan_real_rows"] += missing.sum(axis=0)
            out["nan_log_dtau_not_first"] += int(missing[1:, LOG_DTAU_COL].sum())
            if link["code"] == self.settings.benign_code and facts["receiver_attack_code"] != self.settings.benign_code:
                out["benign_with_attacker_receiver"] += n_windows
            if link["split"] == "train":
                centred = x - shift
                present = ~missing
                out["train_count"] += present.sum(axis=0)
                out["train_sum"] += np.where(present, centred, 0.0).sum(axis=0)
                out["train_sum_sq"] += np.where(present, centred**2, 0.0).sum(axis=0)
        return out

    def selected_sums_file(self, path_str: str) -> dict[str, Any]:
        """Count, sum and sum of squares (around the index shift) of the real rows of the sampled train windows."""
        if self.selected is None:
            raise RuntimeError("no sampled windows set")
        t, shift = self.settings.seq_len, self.index.normalisation_mean
        out = {"count": np.zeros(N_FEATURES), "sum": np.zeros(N_FEATURES), "sum_sq": np.zeros(N_FEATURES), "windows": 0}
        for facts, link in self.links(path_str):
            if link["drop"] or not link["pool"] or link["split"] != "train":
                continue
            for k, start in enumerate(range(0, len(link["x"]), self.settings.crop_stride)):
                if self.window_id(facts, link, k) not in self.selected:
                    continue
                rows = link["x"][start : start + t]
                present = ~np.isnan(rows)
                centred = rows - shift
                out["count"] += present.sum(axis=0)
                out["sum"] += np.where(present, centred, 0.0).sum(axis=0)
                out["sum_sq"] += np.where(present, centred**2, 0.0).sum(axis=0)
                out["windows"] += 1
        return out

    def windows_of_file(self, path_str: str) -> dict[str, dict[str, list]]:
        """Normalises, pads and serialises every window of one file, grouped by output split.

        Returns:
            split -> {"data": window JSON texts, "info": info JSON texts, "n": real rows per window}.
        """
        t, decimals = self.settings.seq_len, self.settings.decimals
        out: dict[str, dict[str, list]] = {}
        for facts, link in self.links(path_str):
            if link["drop"]:
                continue
            x = np.round(self.normaliser.apply(link["x"]), decimals) + 0.0  # -0.0 -> 0.0
            name = self.index.name(link["code"])
            bucket = out.setdefault(link["split"], {"data": [], "info": [], "n": []})
            for k, start in enumerate(range(0, len(x), self.settings.crop_stride)):
                rows = x[start : start + t]
                n = len(rows)
                if n < self.settings.min_messages:
                    continue
                window_id = self.window_id(facts, link, k)
                if link["pool"]:
                    if self.selected is None:
                        raise RuntimeError("mixed-attack candidates met before the draw")
                    if window_id not in self.selected:
                        continue
                padded = np.zeros((t, N_FEATURES))
                padded[:n] = rows
                mask = [1] * n + [0] * (t - n)
                bucket["data"].append(
                    f'{{"id":{json.dumps(window_id)},"x":{json.dumps(padded.tolist(), separators=(",", ":"))},'
                    f'"mask":{json.dumps(mask, separators=(",", ":"))}}}'
                )
                info = {
                    "id": window_id,
                    "family": facts["family"],
                    "scenario": facts["scenario"],
                    "run": facts["run"],
                    "receiver_file": facts["receiver_file"],
                    "receiver": facts["receiver"],
                    "sender": link["sender"],
                    "sender_pseudo": link["sender_pseudo"],
                    "link_window_index": k,
                    "n_messages": n,
                    "bucket": t,
                    "label": link["code"],
                    "label_name": name,
                    "is_attack": int(link["code"] != self.settings.benign_code),
                }
                bucket["info"].append(json.dumps(info, separators=(",", ":")))
                bucket["n"].append(n)
        return out


_CROPPER: LinkCropper | None = None  # set by ParallelFiles before the workers fork


def count_worker(path_str: str) -> dict[str, Any]:
    """Worker entry point of the counting pass (must stay top level)."""
    return _CROPPER.count_file(path_str)


def sums_worker(path_str: str) -> dict[str, Any]:
    """Worker entry point of the sums pass over the sampled attack windows (must stay top level)."""
    return _CROPPER.selected_sums_file(path_str)


def windows_worker(path_str: str) -> dict[str, dict[str, list]]:
    """Worker entry point of the writing pass (must stay top level)."""
    return _CROPPER.windows_of_file(path_str)


class ParallelFiles:
    """Lists the prepared files and runs a worker over them in batches with a fork pool."""

    def __init__(self, settings: EncoderInputSettings) -> None:
        """Stores the settings.

        Args:
            settings: The script settings.
        """
        self.settings = settings
        self.root = pathlib.Path(settings.prepared_dir)

    def files(self, scenario: str | None = None) -> list[str]:
        """Prepared files of the chosen scenarios (or one scenario), sorted so the output order is reproducible."""
        found: list[str] = []
        for name in [scenario] if scenario else self.settings.scenarios:
            folder = self.root / name
            if not folder.is_dir():
                raise FileNotFoundError(f"missing scenario folder {folder}")
            found.extend(str(p) for p in sorted(folder.glob("*/traceJSON-*.json")))
        return found

    def run(self, cropper: LinkCropper, worker: Callable[[str], Any], paths: list[str]) -> Iterator[Any]:
        """Yields the worker's result for every path, in order, one batch of files at a time."""
        global _CROPPER
        _CROPPER = cropper
        context = multiprocessing.get_context("fork")
        with context.Pool(self.settings.workers) as pool:
            for start in range(0, len(paths), self.settings.files_per_batch):
                batch = paths[start : start + self.settings.files_per_batch]
                yield from pool.map(worker, batch, chunksize=4)


FILES = ParallelFiles(SETTINGS)
ALL_FILES = FILES.files()
assert len(ALL_FILES) == len(REGISTRY.file_code)
print(f"{len(ALL_FILES):,} prepared files in {len(SETTINGS.scenarios)} scenario folders")

class CountTotals:
    """Adds up the counting-pass results of all files."""

    def __init__(self, settings: EncoderInputSettings) -> None:
        """Starts empty totals.

        Args:
            settings: The script settings.
        """
        self.settings = settings
        self.kept: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.dropped: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.seen: dict[tuple[str, str], list[int]] = {}
        self.train_count = np.zeros(N_FEATURES)
        self.train_sum = np.zeros(N_FEATURES)
        self.train_sum_sq = np.zeros(N_FEATURES)
        self.nan_real_rows = np.zeros(N_FEATURES, dtype=np.int64)
        self.nan_log_dtau_not_first = 0
        self.duplicate_links = 0
        self.receiver_code_mismatch = 0
        self.benign_with_attacker_receiver = 0
        self.candidates: list[tuple] = []
        self.files = 0

    def add(self, result: dict[str, Any]) -> None:
        """Adds one file's counts."""
        self.files += 1
        t = self.settings.seq_len
        for key, part in result["kept"].items():
            entry = self.kept.setdefault(
                key, {"hist": np.zeros(t + 1, dtype=np.int64), "links": 0, "messages": 0, "vehicles": set()}
            )
            entry["hist"] += part["hist"]
            entry["links"] += part["links"]
            entry["messages"] += part["messages"]
            entry["vehicles"] |= part["vehicles"]
        for key, part in result["dropped"].items():
            entry = self.dropped.setdefault(key, {"links": 0, "messages": 0, "windows": 0, "vehicles": set()})
            for field in ("links", "messages", "windows"):
                entry[field] += part[field]
            entry["vehicles"] |= part["vehicles"]
        for key, (links, messages) in result["seen"].items():
            tally = self.seen.setdefault(key, [0, 0])
            tally[0] += links
            tally[1] += messages
        self.candidates.extend(result["candidates"])
        self.train_count += result["train_count"]
        self.train_sum += result["train_sum"]
        self.train_sum_sq += result["train_sum_sq"]
        self.nan_real_rows += result["nan_real_rows"]
        for field in (
            "nan_log_dtau_not_first",
            "duplicate_links",
            "receiver_code_mismatch",
            "benign_with_attacker_receiver",
        ):
            setattr(self, field, getattr(self, field) + result[field])

    def table(self) -> pd.DataFrame:
        """Windows, messages, links, vehicles, padding and very short windows per split × scenario × class."""
        t, short = self.settings.seq_len, self.settings.short_below
        lengths = np.arange(t + 1)
        rows = []
        for (split, scenario, name), entry in self.kept.items():
            hist = entry["hist"]
            windows = int(hist.sum())
            messages = int((hist * lengths).sum())
            if messages != entry["messages"]:
                raise AssertionError(f"window lengths do not add up to the messages of {split}/{scenario}/{name}")
            rows.append(
                {
                    "split": split,
                    "scenario": scenario,
                    "class": name,
                    "windows": windows,
                    "messages": messages,
                    "links": entry["links"],
                    "vehicles": len(entry["vehicles"]),
                    "windows_1_3": int(hist[1:short].sum()),
                }
            )
        table = pd.DataFrame(rows)
        table["split"] = pd.Categorical(table["split"], self.settings.all_splits, ordered=True)
        return table.sort_values(["split", "scenario", "class"]).set_index(["split", "scenario", "class"])

    def vehicles_by_split(self) -> dict[str, set[str]]:
        """Vehicle keys with at least one kept window, per output split."""
        result: dict[str, set[str]] = {}
        for (split, _, _), entry in self.kept.items():
            result.setdefault(split, set()).update(entry["vehicles"])
        return result

    def dropped_table(self) -> pd.DataFrame:
        """Links, messages, windows (as they would have been cut) and vehicles dropped, per scenario × class × reason."""
        rows = [
            {
                "scenario": scenario,
                "class": name,
                "reason": reason,
                **{f: e[f] for f in ("links", "messages", "windows")},
                "vehicles": len(e["vehicles"]),
            }
            for (scenario, name, reason), e in sorted(self.dropped.items())
        ]
        return pd.DataFrame(rows).set_index(["scenario", "class", "reason"])

    def compare_with_index(self, index: IndexBook) -> pd.DataFrame:
        """Links and messages per scenario × class seen here (kept + dropped) vs in `index.json`."""
        rows = []
        for scenario in self.settings.scenarios:
            for name, recorded in index.counts[scenario].items():
                here = self.seen.get((scenario, name), [0, 0])
                rows.append(
                    {
                        "scenario": scenario,
                        "class": name,
                        "links": here[0],
                        "links_index": recorded["links"],
                        "messages": here[1],
                        "messages_index": recorded["messages"],
                    }
                )
        table = pd.DataFrame(rows).set_index(["scenario", "class"])
        table["match"] = (table["links"] == table["links_index"]) & (table["messages"] == table["messages_index"])
        return table


class MixSampler:
    """Draws the mixed-attack windows of train and val from the counting-pass candidates (seeded, no replacement)."""

    def __init__(self, settings: EncoderInputSettings) -> None:
        self.settings = settings
        self.report: dict[str, Any] = {}

    def draw(self, candidates: list[tuple], benign_windows: dict[str, int]) -> list[tuple]:
        """Returns the drawn candidates; raises if a split has too few.

        Args:
            candidates: (split, window id, n rows, scenario, class name, vehicle key) per candidate window.
            benign_windows: Benign windows per mix split (n_att is computed from them).
        """
        s = self.settings
        rng = np.random.default_rng(s.mix_seed)
        drawn: list[tuple] = []
        for split in s.mix_splits:  # train first, then val, from one generator
            pool = sorted((c for c in candidates if c[0] == split), key=lambda c: c[1])
            ids = [c[1] for c in pool]
            if len(set(ids)) != len(ids):
                raise AssertionError(f"duplicate candidate window ids in {split}")
            n_benign = benign_windows[split]
            n_att = int(round(s.mix_frac / (1.0 - s.mix_frac) * n_benign))
            if n_att > len(pool):
                raise RuntimeError(
                    f"{split}: {len(pool):,} {s.mix_attack} candidate windows, {n_att:,} needed; stopping (report)"
                )
            rows = np.sort(rng.choice(len(pool), size=n_att, replace=False))
            picked = [pool[i] for i in rows.tolist()]
            picked_ids = {c[1] for c in picked}
            drawn += picked
            self.report[split] = {
                "benign_windows": n_benign,
                "candidate_windows": len(pool),
                "candidate_vehicles": len({c[5] for c in pool}),
                "drawn_windows": n_att,
                "drawn_vehicles": len({c[5] for c in picked}),
                "drawn_messages": int(sum(c[2] for c in picked)),
                "attack_share": n_att / (n_att + n_benign),
                "drawn_by_scenario": {sc: sum(c[3] == sc for c in picked) for sc in s.mix_scenarios},
                "unsampled": [c for c in pool if c[1] not in picked_ids],
            }
        return drawn


def add_drawn(counts: CountTotals, drawn: list[tuple], report: dict[str, Any]) -> None:
    """Adds the drawn windows to the kept counts and the undrawn ones to the drops ('attack_mix_not_sampled')."""
    t = counts.settings.seq_len
    for split, window_id, n, scenario, name, vehicle in drawn:
        entry = counts.kept.setdefault(
            (split, scenario, name),
            {"hist": np.zeros(t + 1, dtype=np.int64), "links": 0, "messages": 0, "vehicles": set(), "_links": set()},
        )
        entry.setdefault("_links", set()).add(window_id.rsplit("#", 1)[0])
        entry["hist"][n] += 1
        entry["messages"] += n
        entry["vehicles"].add(vehicle)
    for entry in counts.kept.values():
        if "_links" in entry:
            entry["links"] = len(entry.pop("_links"))
    for split, part in report.items():
        drawn_links = {c[1].rsplit("#", 1)[0] for c in drawn if c[0] == split}
        for _, window_id, n, scenario, name, vehicle in part.pop("unsampled"):
            tally = counts.dropped.setdefault(
                (scenario, name, "attack_mix_not_sampled"),
                {"links": 0, "messages": 0, "windows": 0, "vehicles": set(), "_links": set()},
            )
            link = window_id.rsplit("#", 1)[0]
            if link not in drawn_links:
                tally.setdefault("_links", set()).add(link)
            tally["messages"] += n
            tally["windows"] += 1
            tally["vehicles"].add(vehicle)
    for tally in counts.dropped.values():
        if "_links" in tally:
            tally["links"] = len(tally.pop("_links"))
    note = "links = links of which no window was drawn; windows / messages = every undrawn candidate window"
    counts.dropped_note = note


_start = time.perf_counter()
COUNTS = CountTotals(SETTINGS)
for _result in FILES.run(LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY), count_worker, ALL_FILES):
    COUNTS.add(_result)
COUNT_SECONDS = time.perf_counter() - _start
_benign_windows = {
    split: int(sum(e["hist"].sum() for (sp, _, name), e in COUNTS.kept.items() if sp == split and name == "Benign"))
    for split in SETTINGS.mix_splits
}
SAMPLER = MixSampler(SETTINGS)
DRAWN = SAMPLER.draw(COUNTS.candidates, _benign_windows)
SELECTED_IDS = frozenset(c[1] for c in DRAWN)
assert len(SELECTED_IDS) == len(DRAWN)
COUNTS.candidates = []  # free the candidate list
add_drawn(COUNTS, DRAWN, SAMPLER.report)
_start = time.perf_counter()
_mix_files = [p for sc in SETTINGS.mix_scenarios for p in FILES.files(sc)]
_mix_sums = {"count": np.zeros(N_FEATURES), "sum": np.zeros(N_FEATURES), "sum_sq": np.zeros(N_FEATURES), "windows": 0}
for _r in FILES.run(LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY, selected=SELECTED_IDS), sums_worker, _mix_files):
    for _k in _mix_sums:
        _mix_sums[_k] = _mix_sums[_k] + _r[_k]
SUMS_SECONDS = time.perf_counter() - _start
assert _mix_sums["windows"] == SAMPLER.report["train"]["drawn_windows"], _mix_sums["windows"]
NORMALISER = TrainNormaliser(FEATURE_NAMES, INDEX.normalisation_mean).fit_from_sums(
    COUNTS.train_count + _mix_sums["count"],
    COUNTS.train_sum + _mix_sums["sum"],
    COUNTS.train_sum_sq + _mix_sums["sum_sq"],
)
BENIGN_ONLY_NORMALISER = TrainNormaliser(FEATURE_NAMES, INDEX.normalisation_mean).fit_from_sums(
    COUNTS.train_count, COUNTS.train_sum, COUNTS.train_sum_sq
)
INDEX_CHECK = COUNTS.compare_with_index(INDEX)
TABLE = COUNTS.table()
DROPPED = COUNTS.dropped_table()
_vehicles = COUNTS.vehicles_by_split()
_other_nan = {f: int(n) for f, n in zip(FEATURE_NAMES, COUNTS.nan_real_rows) if n and f != "log_dtau"}
assert not _other_nan, f"missing values outside log_dtau: {_other_nan}"
assert COUNTS.nan_log_dtau_not_first == 0, "a missing log_dtau that is not the first message of its link"
assert COUNTS.duplicate_links == 0, "two links with the same (pseudonym, sender) in one file: window ids would clash"
assert COUNTS.receiver_code_mismatch == 0, "receiver_attack_code differs from the code in the trace file name"
assert not any(reason in ("no_split", "other_code") for _, _, reason in COUNTS.dropped), DROPPED
assert INDEX_CHECK["match"].all(), INDEX_CHECK[~INDEX_CHECK["match"]]
for _a, _b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not (_vehicles.get(_a, set()) & _vehicles.get(_b, set())), f"a vehicle in {_a} and {_b}"  # RULE 3
for _split in dict(SETTINGS.attack_splits).values():
    assert all(SPLIT.split_of[v] == "test" for v in _vehicles.get(_split, set())), _split
_benign_splits = set(SETTINGS.vehicle_splits)
_mix_name = INDEX.name(SETTINGS.mix_code)
for _split in SETTINGS.vehicle_splits:
    _expected = {"Benign", _mix_name} if _split in SETTINGS.mix_splits else {"Benign"}
    assert set(TABLE.xs(_split, level="split").reset_index()["class"]) == _expected, _split
for _split in SETTINGS.mix_splits:
    _rep = SAMPLER.report[_split]
    assert abs(_rep["drawn_windows"] - SETTINGS.mix_frac * (_rep["drawn_windows"] + _rep["benign_windows"])) <= 1
    assert all(SPLIT.split_of[c[5]] == _split for c in DRAWN if c[0] == _split), f"drawn {_split} vehicle elsewhere"
    assert all(c[3] in SETTINGS.mix_scenarios and c[4] == _mix_name for c in DRAWN if c[0] == _split)
assert _benign_windows == {s: _base_meta["counts_by_split"][s]["windows"] for s in SETTINGS.mix_splits}, _benign_windows
print(
    f"counted {COUNTS.files:,} files in {COUNT_SECONDS:.1f} s; sums pass over {len(_mix_files):,} files in {SUMS_SECONDS:.1f} s"
)
print("draw:", json.dumps(SAMPLER.report, indent=1))
print(INDEX_CHECK.to_string())
print("\ndropped:\n" + DROPPED.to_string())
print(
    pd.DataFrame(
        {
            "mean": NORMALISER.mean,
            "std": NORMALISER.std,
            "n_values": NORMALISER.n_values,
            "benign_only_mean": BENIGN_ONLY_NORMALISER.mean,
            "benign_only_std": BENIGN_ONLY_NORMALISER.std,
        },
        index=FEATURE_NAMES,
    ).round(4)
)
print(
    f"Takeaway: {int(TABLE['windows'].sum()):,} windows from {int(TABLE['links'].sum()):,} kept links; "
    f"totals match index.json; normalisation from {int(NORMALISER.n_values[0]):,} mixed train rows "
    f"({int(BENIGN_ONLY_NORMALISER.n_values[0]):,} benign)."
)

class SplitReport:
    """Per-split summaries of the counting-pass table."""

    def __init__(self, table: pd.DataFrame, settings: EncoderInputSettings) -> None:
        """Stores the table.

        Args:
            table: `CountTotals.table()`.
            settings: The script settings.
        """
        self.table = table
        self.settings = settings

    def summarise(self, part: pd.DataFrame) -> dict[str, float | int]:
        """Windows, messages, links, padding share and 1–3-row share of a slice of the table."""
        windows = int(part["windows"].sum())
        messages = int(part["messages"].sum())
        return {
            "windows": windows,
            "messages": messages,
            "links": int(part["links"].sum()),
            "padding_share": round(1.0 - messages / (windows * self.settings.seq_len), 4) if windows else 0.0,
            "windows_1_3": int(part["windows_1_3"].sum()),
            "share_1_3": round(float(part["windows_1_3"].sum()) / windows, 4) if windows else 0.0,
        }

    def per_split(self, vehicles: dict[str, set[str]]) -> pd.DataFrame:
        """One row per output split, with its vehicle count."""
        rows = {}
        for split in self.settings.all_splits:
            part = self.table.xs(split, level="split") if split in self.table.index.get_level_values(0) else None
            rows[split] = (self.summarise(part) if part is not None else {}) | {
                "vehicles": len(vehicles.get(split, set()))
            }
        return pd.DataFrame.from_dict(rows, orient="index")

    def per_split_scenario_class(self) -> dict[str, dict[str, dict[str, dict]]]:
        """split -> scenario -> class -> counts, padding share and 1–3-row share."""
        result: dict[str, dict[str, dict[str, dict]]] = {}
        for (split, scenario, name), row in self.table.iterrows():
            frame = row.to_frame().T
            result.setdefault(str(split), {}).setdefault(scenario, {})[name] = self.summarise(frame) | {
                "vehicles": int(row["vehicles"])
            }
        return result


REPORT = SplitReport(TABLE, SETTINGS)
PER_SPLIT = REPORT.per_split(_vehicles)
print(TABLE.to_string())
print()
print(PER_SPLIT.to_string())
_overall = REPORT.summarise(TABLE)
print(
    f"Takeaway: {_overall['windows']:,} windows, padding {_overall['padding_share']:.1%}; benign train / val / test = "
    f"{int(PER_SPLIT.loc['train', 'windows']):,} / {int(PER_SPLIT.loc['val', 'windows']):,} / "
    f"{int(PER_SPLIT.loc['test', 'windows']):,} windows."
)

class SizeEstimator:
    """Projects the output size from a sample of serialised files."""

    def __init__(self, settings: EncoderInputSettings, files: ParallelFiles) -> None:
        """Stores collaborators.

        Args:
            settings: The script settings.
            files: File lister and parallel runner.
        """
        self.settings = settings
        self.files = files

    def sample(self) -> list[str]:
        """Evenly spaced files of every scenario."""
        picked = []
        for scenario in self.settings.scenarios:
            paths = self.files.files(scenario)
            step = max(1, len(paths) // self.settings.size_sample_files)
            picked += paths[::step][: self.settings.size_sample_files]
        return picked

    def bytes_per_window(self, cropper: LinkCropper) -> pd.DataFrame:
        """Mean plain and gzipped bytes per window (data + info) for each output split's class."""
        data: dict[str, list[str]] = {}
        info: dict[str, list[str]] = {}
        for result in self.files.run(cropper, windows_worker, self.sample()):
            for split, part in result.items():
                name = "benign" if split in self.settings.vehicle_splits else split
                data.setdefault(name, []).extend(part["data"])
                info.setdefault(name, []).extend(part["info"])
        rows = {}
        for name in data:
            plain = len(",".join(data[name]).encode()) + len(",".join(info[name]).encode())
            packed = len(gzip.compress(",".join(data[name]).encode(), 6)) + len(
                gzip.compress(",".join(info[name]).encode(), 6)
            )
            rows[name] = {
                "sample_windows": len(data[name]),
                "plain": plain / len(data[name]),
                "gzip": packed / len(data[name]),
            }
        return pd.DataFrame(rows).T

    def project(self, per_window: pd.DataFrame, per_split: pd.DataFrame) -> pd.DataFrame:
        """Projected plain and gzipped bytes per output split."""
        rows = {}
        for split, row in per_split.iterrows():
            name = "benign" if split in self.settings.vehicle_splits else split
            rows[split] = {
                "windows": int(row["windows"]),
                "plain_gb": row["windows"] * per_window.loc[name, "plain"] / 1e9,
                "gzip_gb": row["windows"] * per_window.loc[name, "gzip"] / 1e9,
            }
        return pd.DataFrame(rows).T


_estimator = SizeEstimator(SETTINGS, FILES)
_per_window = _estimator.bytes_per_window(
    LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY, NORMALISER, route_all=True, selected=SELECTED_IDS)
)
SIZE = _estimator.project(_per_window, PER_SPLIT)
PLAIN_BYTES = float(SIZE["plain_gb"].sum() * 1e9 * 1.10)  # 10% safety on top of the sample projection
USE_GZIP = PLAIN_BYTES > SETTINGS.gzip_above_gb * 1e9
PROJECTED_BYTES = float(SIZE["gzip_gb"].sum() * 1e9 * 1.10) if USE_GZIP else PLAIN_BYTES
EXISTING_BYTES = folder_bytes(pathlib.Path(SETTINGS.out_dir)) if SETTINGS.overwrite else 0
print(_per_window.round(1).to_string())
print(SIZE.round(3).to_string())
GUARD.check(PROJECTED_BYTES, already_there=EXISTING_BYTES)
print(
    f"Takeaway: plain JSON projected at {PLAIN_BYTES / 1e9:.2f} GB (incl. 10% safety) -> "
    f"{'gzipped shards (.json.gz)' if USE_GZIP else 'plain JSON shards (the T48_benign layout)'}, "
    f"{PROJECTED_BYTES / 1e9:.2f} GB; {(GUARD.allowance() + EXISTING_BYTES) / 1e9:.1f} GB may be written."
)

class ShardedSplitWriter:
    """Streams serialised windows into per-split shards of a fixed size."""

    def __init__(self, settings: EncoderInputSettings, guard: DiskGuard, use_gzip: bool) -> None:
        """Prepares the output folder.

        Args:
            settings: The script settings.
            guard: Disk guard, checked before every shard.
            use_gzip: Write `.json.gz` shards instead of plain JSON.
        """
        self.settings = settings
        self.guard = guard
        self.use_gzip = use_gzip
        self.out_dir = pathlib.Path(settings.out_dir).resolve()
        root = pathlib.Path(settings.allowed_out_root).resolve()
        if not self.out_dir.is_relative_to(root):
            raise PermissionError(f"refusing to write to {self.out_dir}: outside {root}")
        self.buffers: dict[str, dict[str, list]] = {}
        self.numbers: dict[str, int] = {}
        self.shards: list[dict[str, Any]] = []
        self.header = (
            f'{{"seq_len":{settings.seq_len},"max_seq_len":{settings.seq_len},'
            f'"features":{json.dumps(list(FEATURE_NAMES), separators=(",", ":"))},"windows":['
        )

    def prepare_folder(self) -> None:
        """Creates the output folder; clears a previous output only when overwrite is set."""
        if self.out_dir.exists() and any(self.out_dir.iterdir()):
            if not self.settings.overwrite:
                raise FileExistsError(f"{self.out_dir} is not empty; set overwrite=True to replace it")
            shutil.rmtree(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, split: str, part: dict[str, list]) -> None:
        """Appends one file's windows of a split; writes full shards."""
        buffer = self.buffers.setdefault(split, {"data": [], "info": [], "n": []})
        for field in ("data", "info", "n"):
            buffer[field].extend(part[field])
        while len(buffer["data"]) >= self.settings.shard_size:
            self.flush(split, self.settings.shard_size)

    def flush(self, split: str, count: int | None = None) -> None:
        """Writes the first `count` buffered windows of a split (all when None) as one shard."""
        buffer = self.buffers[split]
        count = len(buffer["data"]) if count is None else count
        if count == 0:
            return
        if self.guard.allowance() < 0:
            raise RuntimeError("free space dropped below the margin while writing; stopped")
        number = self.numbers.get(split, 0)
        self.numbers[split] = number + 1
        relative = f"{split}/b{self.settings.seq_len:02d}"
        (self.out_dir / relative).mkdir(parents=True, exist_ok=True)
        suffix = ".json.gz" if self.use_gzip else ".json"
        name = f"part-{number:05d}"
        data_text = self.header + ",".join(buffer["data"][:count]) + "]}"
        info_text = (
            f'{{"split":{json.dumps(split)},"bucket":{self.settings.seq_len},"shard":"{name}","windows":['
            + ",".join(buffer["info"][:count])
            + "]}"
        )
        self.write_text(self.out_dir / relative / f"{name}{suffix}", data_text)
        self.write_text(self.out_dir / relative / f"{name}_info{suffix}", info_text)
        self.shards.append(
            {
                "split": split,
                "bucket": self.settings.seq_len,
                "file": f"{relative}/{name}{suffix}",
                "info": f"{relative}/{name}_info{suffix}",
                "windows": count,
                "messages": int(sum(buffer["n"][:count])),
            }
        )
        for field in ("data", "info", "n"):
            del buffer[field][:count]

    def write_text(self, path: pathlib.Path, text: str) -> None:
        """Writes one shard file, gzipped or plain."""
        if self.use_gzip:
            with gzip.open(path, "wt", compresslevel=6) as handle:
                handle.write(text)
        else:
            path.write_text(text)

    def close(self) -> None:
        """Writes what is left in every buffer."""
        for split in self.settings.all_splits:
            if split in self.buffers:
                self.flush(split)


_start = time.perf_counter()
WRITER = ShardedSplitWriter(SETTINGS, GUARD, USE_GZIP)
WRITER.prepare_folder()
_writer_cropper = LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY, NORMALISER, selected=SELECTED_IDS)
for _result in FILES.run(_writer_cropper, windows_worker, ALL_FILES):
    for _split, _part in _result.items():
        WRITER.add(_split, _part)
WRITER.close()
WRITE_SECONDS = time.perf_counter() - _start
SHARDS = pd.DataFrame(WRITER.shards)
_written = SHARDS.groupby("split").agg(
    shards=("file", "size"), windows=("windows", "sum"), messages=("messages", "sum")
)
print(_written.to_string())
for _split, _row in _written.iterrows():
    assert _row["windows"] == PER_SPLIT.loc[_split, "windows"] and _row["messages"] == PER_SPLIT.loc[_split, "messages"]
OUTPUT_BYTES = folder_bytes(WRITER.out_dir)
print(
    f"Takeaway: wrote {len(SHARDS)} shards, {OUTPUT_BYTES / 1e9:.2f} GB, in {WRITE_SECONDS:.0f} s; counts match the counting pass."
)

class MetadataWriter:
    """Builds and writes metadata.json for the encoder input folder."""

    def __init__(self, settings: EncoderInputSettings) -> None:
        self.settings = settings

    @staticmethod
    def provenance() -> dict[str, Any]:
        """Library versions and a UTC timestamp."""


        return {
            "script": "src/pipeline/all/encoder_input_T32_mix10.py",
            "settings_attack": SETTINGS.mix_attack,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    @staticmethod
    def plain(value: Any) -> Any:
        """Turns numpy scalars into plain Python values for JSON."""
        return value.item() if isinstance(value, np.generic) else value

    def write(self, out_dir: pathlib.Path, content: dict[str, Any]) -> dict[str, Any]:
        """Writes metadata.json and returns its content."""
        with open(out_dir / "metadata.json", "w") as handle:
            json.dump(content, handle, indent=1, default=self.plain)
        return content


_excluded = {
    reason: {
        "links": int(part["links"].sum()),
        "messages": int(part["messages"].sum()),
        "windows": int(part["windows"].sum()),
        "vehicles": int(part["vehicles"].sum()),
        "by_scenario_class": {
            f"{scenario}/{name}": {k: int(v) for k, v in row.items()}
            for (scenario, name), row in part.droplevel("reason").iterrows()
        },
    }
    for reason, part in DROPPED.groupby(level="reason")
}
for _reason in ("benign_attacker_sender", "attack_train_val", "attack_mix_not_sampled", "unknown_label", "empty"):
    _excluded.setdefault(_reason, {"links": 0, "messages": 0, "windows": 0, "vehicles": 0, "by_scenario_class": {}})
_excluded["_note"] = (
    "vehicles = sum over scenario folders of distinct vehicle keys; windows = how many windows the dropped links "
    "would have given"
)
_excluded["_note_attack_mix_not_sampled"] = COUNTS.dropped_note
_s = SETTINGS
_by_class = TABLE.groupby(level=["split", "class"], observed=True)[["windows", "messages", "links"]].sum()
COUNTS_BY_SPLIT_CLASS: dict[str, dict[str, dict[str, Any]]] = {}
for (_split, _name), _row in _by_class.iterrows():
    _split_windows = int(PER_SPLIT.loc[str(_split), "windows"])
    COUNTS_BY_SPLIT_CLASS.setdefault(str(_split), {})[_name] = {
        "windows": int(_row["windows"]),
        "messages": int(_row["messages"]),
        "links": int(_row["links"]),
        "vehicles": len(
            set().union(*(e["vehicles"] for (sp, _, nm), e in COUNTS.kept.items() if sp == str(_split) and nm == _name))
        ),
        "share_of_split_windows": round(int(_row["windows"]) / _split_windows, 6),
    }
MIX = {
    "attack": _s.mix_attack,
    "attack_code": _s.mix_code,
    "attack_class": INDEX.name(_s.mix_code),
    "attack_scenarios": list(_s.mix_scenarios),
    "frac": _s.mix_frac,
    "seed": _s.mix_seed,
    "splits": list(_s.mix_splits),
    "rule": (
        f"train / val = every benign window of {_s.base_input} (same ids, same raw rows) + windows of attack code "
        f"{_s.mix_code} from {list(_s.mix_scenarios)} whose sender vehicle key is in that split, cut like the "
        "test_<attack> windows; candidates sorted by window id, numpy default_rng(seed) draws without replacement "
        "n_att = round(frac / (1 - frac) * n_benign) for train, then for val (one generator)"
    ),
    "draw": SAMPLER.report,
    "counts_by_split_class": COUNTS_BY_SPLIT_CLASS,
    "normalisation_benign_only_for_reference": {
        "mean": [float(v) for v in BENIGN_ONLY_NORMALISER.mean],
        "std": [float(v) for v in BENIGN_ONLY_NORMALISER.std],
        "note": "what T32_benign's benign-train fit gives on this prepared data; NOT used for the shards",
    },
    "test_splits": "test, test_gridsybil, test_datareplay, test_dosrandom, test_dosdisruptive = T32_benign's windows",
    "labels": "only in the _info files (label = attack code, is_attack); feature shards hold id, x, mask",
}
METADATA = MetadataWriter(SETTINGS).write(
    WRITER.out_dir,
    {
        "dataset": (
            f"all 8 scenario folders, T = 32, train / val = benign + {_s.mix_frac:.0%} {INDEX.name(_s.mix_code)} "
            "windows of train / val vehicles; test = benign; test_<attack> = attack windows of the test vehicles"
        ),
        "mix": MIX,
        "base_input": _s.base_input,
        "features": list(FEATURE_NAMES),
        "max_seq_len": _s.seq_len,
        "buckets": [_s.seq_len],
        "format": "gzipped JSON (.json.gz)" if USE_GZIP else "plain JSON (the T48_benign layout)",
        "layout": (
            f"<split>/b{_s.seq_len}/part-XXXXX{'.json.gz' if USE_GZIP else '.json'} (id, x {_s.seq_len} x 13 "
            "normalised, 4 decimals, mask; no labels) + part-XXXXX_info (same order: family, scenario, run, "
            "receiver_file, receiver, sender, sender_pseudo, link_window_index, n_messages, bucket, label, label_name, "
            "is_attack)"
        ),
        "rules": {
            "crop": (
                f"each link cut into consecutive non-overlapping crops of at most {_s.seq_len} messages (stride "
                f"{_s.crop_stride}); the last one may be short; every crop padded to {_s.seq_len} rows with a prefix "
                f"mask; min_messages {_s.min_messages} (every message of a kept link in exactly one window)"
            ),
            "split": (
                "the T32_benign 80 / 10 / 10 split by physical vehicle over all 8 folders, re-derived and checked "
                "key by key against T32_benign/metadata.json (no RULE 3 change); " + SPLIT.report["rule"]
            ),
            "benign_windows": (
                f"benign windows of train / val / test = links whose sender has code {_s.benign_code} in its folder and is not "
                "an attacker there by the index.json labels or the attack code of its own trace file"
            ),
            "evaluation_splits": (
                "attack windows of the test vehicles: "
                + ", ".join(f"{name} = code {code}" for code, name in _s.attack_splits)
                + f"; attack windows of train / val vehicles are dropped except the drawn code {_s.mix_code} windows (mix)"
            ),
            "normalisation": "mean / std of the real rows of the mixed train windows (benign + drawn attack), applied to every split",
            "window_id": "<receiver_file>#<sender_pseudo>-<sender>#<window index in the link>",
        },
        "settings": {
            k: ([list(p) for p in v] if k == "attack_splits" else list(v) if isinstance(v, tuple) else v)
            for k, v in dataclasses.asdict(SETTINGS).items()
        },
        "normalisation": NORMALISER.to_dict(),
        "split": {k: v for k, v in SPLIT.report.items()},
        "attackers": REGISTRY.summary(),
        "counts_by_split": {
            split: {k: (float(v) if k in ("padding_share", "share_1_3") else int(v)) for k, v in row.items()}
            for split, row in PER_SPLIT.iterrows()
        },
        "counts_by_split_scenario_class": REPORT.per_split_scenario_class(),
        "excluded": _excluded,
        "benign_windows_with_attacker_receiver": int(COUNTS.benign_with_attacker_receiver),
        "padding": {"overall": _overall["padding_share"], "share_1_3_overall": _overall["share_1_3"]},
        "f11_note": (
            "DataReplay / DoS attackers rotate pseudonyms every 1-2 messages, so most of their windows hold 1-3 real "
            "rows; window length alone separates them from benign windows (see share_1_3 per split)"
        ),
        "f1_note": SPLIT.report["f1_note"] + "; all family copies are kept and each window records its family",
        "f14_limitation": SPLIT.report["f14_limitation"],
        "index_check": "links and messages per scenario x class (kept + dropped) equal index.json counts",
        "size_bytes": OUTPUT_BYTES,
        "runtime_seconds": {
            "counting": round(COUNT_SECONDS, 1),
            "sums": round(SUMS_SECONDS, 1),
            "writing": round(WRITE_SECONDS, 1),
        },
        "shards": WRITER.shards,
        "source": {"prepared_dir": _s.prepared_dir, "scenarios": list(_s.scenarios), "index": INDEX.source},
        "provenance": MetadataWriter.provenance(),
    },
)
print(json.dumps(METADATA["counts_by_split"], indent=1))
print(json.dumps(COUNTS_BY_SPLIT_CLASS, indent=1))
print(f"Takeaway: metadata.json written ({len(METADATA['shards'])} shards listed).")

def read_text(path: pathlib.Path) -> str:
    """Reads a shard file, gzipped or plain."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return handle.read()
    return path.read_text()


def check_shard_worker(entry: dict[str, Any]) -> dict[str, Any]:
    """Checks one shard against its info file (worker function, must stay top level)."""
    out_dir = pathlib.Path(SETTINGS.out_dir)
    t = SETTINGS.seq_len
    data = json.loads(read_text(out_dir / entry["file"]))
    info = json.loads(read_text(out_dir / entry["info"]))["windows"]
    assert data["seq_len"] == t and data["features"] == list(FEATURE_NAMES), entry["file"]
    assert len(data["windows"]) == len(info) == entry["windows"], entry
    keys, ids, vehicles, labels, messages, short, attack = set(), [], set(), set(), 0, 0, 0
    for window, row in zip(data["windows"], info):
        keys |= set(window)
        x = np.asarray(window["x"], dtype=np.float64)
        mask = np.asarray(window["mask"], dtype=np.int64)
        n = row["n_messages"]
        assert window["id"] == row["id"], (window["id"], row["id"])
        assert x.shape == (t, N_FEATURES) and mask.shape == (t,), window["id"]
        assert not np.isnan(x).any(), f"missing value in {window['id']}"
        assert 1 <= n <= t and int(mask.sum()) == n and (mask[:n] == 1).all(), f"bad mask in {window['id']}"
        assert np.all(x[n:] == 0.0), f"non-zero padding in {window['id']}"
        ids.append(row["id"])
        vehicles.add(vehicle_key(row["scenario"], row["sender"]))
        labels.add(row["label"])
        attack += row["is_attack"]
        messages += n
        short += n < SETTINGS.short_below
    return {
        "split": entry["split"],
        "keys": keys,
        "ids": ids,
        "vehicles": vehicles,
        "labels": labels,
        "messages": messages,
        "short": short,
        "attack": attack,
    }


_start = time.perf_counter()
with multiprocessing.get_context("fork").Pool(SETTINGS.workers) as _pool:
    _checked = _pool.map(check_shard_worker, WRITER.shards, chunksize=2)
_ids_seen: set[str] = set()
_n_ids = 0
_by_split: dict[str, dict[str, Any]] = {}
for _c in _checked:
    assert _c["keys"] == {"id", "x", "mask"}, _c["keys"]  # no labels in feature shards
    _n_ids += len(_c["ids"])
    _ids_seen.update(_c["ids"])
    _agg = _by_split.setdefault(
        _c["split"], {"windows": 0, "messages": 0, "short": 0, "attack": 0, "vehicles": set(), "labels": set()}
    )
    _agg["windows"] += len(_c["ids"])
    _agg["messages"] += _c["messages"]
    _agg["short"] += _c["short"]
    _agg["attack"] += _c["attack"]
    _agg["vehicles"] |= _c["vehicles"]
    _agg["labels"] |= _c["labels"]
assert _n_ids == len(_ids_seen), f"{_n_ids - len(_ids_seen)} duplicate window ids"
for _a, _b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not (_by_split[_a]["vehicles"] & _by_split[_b]["vehicles"]), f"vehicle in {_a} and {_b}"  # RULE 3
for _split in SETTINGS.vehicle_splits:
    _expected = {SETTINGS.benign_code, SETTINGS.mix_code} if _split in SETTINGS.mix_splits else {SETTINGS.benign_code}
    assert _by_split[_split]["labels"] == _expected, (_split, _by_split[_split]["labels"])
    assert all(SPLIT.split_of[v] == _split for v in _by_split[_split]["vehicles"]), _split
for _code, _split in SETTINGS.attack_splits:
    assert _by_split[_split]["labels"] == {_code}, (_split, _by_split[_split]["labels"])
    assert _by_split[_split]["vehicles"] <= set(SPLIT.report["vehicle_ids"]["test"]), _split
for _split in SETTINGS.mix_splits:
    _a = _by_split[_split]["attack"]
    assert _a == SAMPLER.report[_split]["drawn_windows"], (_split, _a)
    assert abs(_a - SETTINGS.mix_frac * _by_split[_split]["windows"]) <= 1, (_split, _a / _by_split[_split]["windows"])
    print(
        f"{_split}: {_a:,} / {_by_split[_split]['windows']:,} attack windows = {_a / _by_split[_split]['windows']:.4%}"
    )
for _split, _agg in _by_split.items():
    assert _agg["windows"] == PER_SPLIT.loc[_split, "windows"] and _agg["messages"] == PER_SPLIT.loc[_split, "messages"]
    assert _agg["short"] == PER_SPLIT.loc[_split, "windows_1_3"], _split
print(f"checked {len(WRITER.shards)} shards in {time.perf_counter() - _start:.0f} s")
print(
    pd.DataFrame(
        {
            s: {
                "windows": a["windows"],
                "messages": a["messages"],
                "vehicles": len(a["vehicles"]),
                "labels": sorted(a["labels"]),
            }
            for s, a in _by_split.items()
        }
    ).T.to_string()
)
print(
    f"Takeaway: all checks passed: {_n_ids:,} unique windows, no vehicle in two of train / val / test, labels as "
    f"intended; total script time {time.perf_counter() - _NOTEBOOK_START:.0f} s."
)
