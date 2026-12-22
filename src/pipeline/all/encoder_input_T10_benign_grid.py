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
    """Settings for building the benign (all folders) + GridSybil T = 10 supervised encoder input.

    Attributes:
        prepared_dir: Folder of prepared files plus `index.json` (read only here).
        out_dir: Where the shards go.
        allowed_out_root: The only folder the writer may write into.
        seq_len: Maximum messages per window (T); every window is padded to this length.
        crop_stride: Messages between two crop starts; equal to `seq_len` means no overlap.
        min_messages: Windows with fewer real messages are dropped (1 keeps every window).
        scenarios: Scenario folders to read.
        benign_code: Attack code of genuine senders (binary label 0).
        attack_code: Attack code of the kept attack class (GridSybil, binary label 1); other attack codes are dropped.
        attack_name: Class name of the kept attack code.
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
    """

    prepared_dir: str = "src/data/prepared_data"
    out_dir: str = "src/data/encoder_input/all/T10_benign_grid"
    allowed_out_root: str = "src/data/encoder_input/all"
    seq_len: int = 10
    crop_stride: int = 10
    min_messages: int = 1
    scenarios: tuple[str, ...] = ALL_SCENARIOS
    benign_code: int = 0
    attack_code: int = 16
    attack_name: str = "GridSybil"
    test_frac: float = 0.075
    val_frac: float = 0.075
    split_seed: int = 0
    short_below: int = 4
    shard_size: int = 32_000  # 10,000 x 32 / T windows: about the T32 shard size
    decimals: int = 4
    gzip_above_gb: float = 20.0  # plain JSON shards as in T32 (gzip only if absurdly large)
    workers: int = 3
    files_per_batch: int = 512
    size_sample_files: int = 24
    disk_margin_gb: float = 5.0
    overwrite: bool = False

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
        if self.benign_code == self.attack_code:
            raise ValueError("benign_code must not be the attack code")
        if self.workers < 1 or self.shard_size < 1 or self.files_per_batch < 1:
            raise ValueError("workers, shard_size and files_per_batch must be >= 1")
        out = pathlib.Path(self.out_dir).resolve()
        if out.is_relative_to(pathlib.Path("src/data/VeReMi-Dataset").resolve()):
            raise ValueError("out_dir must not be inside the raw trace directory")
        if not out.is_relative_to(pathlib.Path(self.allowed_out_root).resolve()):
            raise ValueError(f"out_dir {out} is outside the allowed folder {self.allowed_out_root}")

    @property
    def vehicle_splits(self) -> tuple[str, ...]:
        """The benign splits, which are also the vehicle splits."""
        return ("train", "val", "test")

    @property
    def all_splits(self) -> tuple[str, ...]:
        """Every output split (the vehicle splits; there are no separate evaluation splits)."""
        return self.vehicle_splits

    def binary_label(self, code: int) -> int:
        """Binary label of a kept attack code: benign 0, the kept attack class 1."""
        if code == self.benign_code:
            return 0
        if code == self.attack_code:
            return 1
        raise ValueError(f"attack code {code} is not kept")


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
    """The 85 / 7.5 / 7.5 train / val / test split by physical vehicle, stratified by (group, class of the vehicle).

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
                f"max(1, round({s.val_frac} n)), train = rest (the T48_tvt / T32_benign rule)"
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
_strata = pd.DataFrame(SPLIT.report["per_stratum"]).T
_strata["val_share"] = (_strata["val"] / _strata["total"]).round(4)
_strata["test_share"] = (_strata["test"] / _strata["total"]).round(4)
print(_strata.to_string())
print("attacker vehicles:", json.dumps(REGISTRY.summary()))
print(
    f"Takeaway: {len(SPLIT.split_of):,} vehicle keys split {SPLIT.report['vehicles']} over {len(_strata)} strata; "
    "⚠ RULE 3: this is a new 85 / 7.5 / 7.5 split over all 8 folders."
)

class TrainNormaliser:
    """Per-feature mean / std from the real rows of the train windows (benign + GridSybil), built from streamed sums.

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
            "fitted_on": "train windows (benign + GridSybil), real rows only (missing first log_dtau of a link skipped)",
            "applied_to": "every split",
            "missing_log_dtau": "first message of each link has no previous message; stored as 0 (= train mean)",
            "padding": "padding rows are 0 in every feature; mask = 0 marks them",
        }


class LinkCropper:
    """Reads one prepared receiver file, routes its links to a split, and crops them into 10-row windows."""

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
        "attack_code",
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
    ) -> None:
        """Stores collaborators.

        Args:
            settings: The script settings.
            index: Labels lookup.
            split: Vehicle split lookup.
            registry: Attacker vehicles.
            normaliser: Fitted normaliser; needed only by `windows_of_file`.
            route_all: Unused here (kept for the shared constructor signature of the T32_benign script).
        """
        self.settings = settings
        self.index = index
        self.split = split
        self.registry = registry
        self.normaliser = normaliser
        self.route_all = route_all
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
        if code == self.settings.attack_code:
            return vehicle_split, ""
        return None, "attack_not_kept"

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
            }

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
                padded = np.zeros((t, N_FEATURES))
                padded[:n] = rows
                mask = [1] * n + [0] * (t - n)
                window_id = f"{facts['receiver_file']}#{link['sender_pseudo']}-{link['sender']}#{k}"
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
                    "label": self.settings.binary_label(link["code"]),
                    "label_name": name,
                    "attack_code": link["code"],
                    "is_attack": int(link["code"] != self.settings.benign_code),
                }
                bucket["info"].append(json.dumps(info, separators=(",", ":")))
                bucket["n"].append(n)
        return out


_CROPPER: LinkCropper | None = None  # set by ParallelFiles before the workers fork


def count_worker(path_str: str) -> dict[str, Any]:
    """Worker entry point of the counting pass (must stay top level)."""
    return _CROPPER.count_file(path_str)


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


_start = time.perf_counter()
COUNTS = CountTotals(SETTINGS)
for _result in FILES.run(LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY), count_worker, ALL_FILES):
    COUNTS.add(_result)
COUNT_SECONDS = time.perf_counter() - _start
NORMALISER = TrainNormaliser(FEATURE_NAMES, INDEX.normalisation_mean).fit_from_sums(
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
for _split in SETTINGS.vehicle_splits:
    assert all(SPLIT.split_of[v] == _split for v in _vehicles.get(_split, set())), _split
assert set(TABLE.reset_index()["class"]) == {"Benign", SETTINGS.attack_name}, set(TABLE.reset_index()["class"])
_flat = TABLE.reset_index()
assert set(_flat.loc[_flat["class"] == SETTINGS.attack_name, "scenario"]) <= {
    "GridSybil_0709",
    "GridSybil_1416",
}
print(f"counted {COUNTS.files:,} files in {COUNT_SECONDS:.1f} s")
print(INDEX_CHECK.to_string())
print("\ndropped:\n" + DROPPED.to_string())
print(
    pd.DataFrame(
        {"mean": NORMALISER.mean, "std": NORMALISER.std, "n_values": NORMALISER.n_values}, index=FEATURE_NAMES
    ).round(4)
)
print(
    f"Takeaway: {int(TABLE['windows'].sum()):,} windows from {int(TABLE['links'].sum()):,} kept links; "
    f"totals match index.json; normalisation from {int(NORMALISER.n_values[0]):,} train rows (benign + GridSybil)."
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

    def per_split_class(self, vehicles: dict[tuple[str, str], set[str]]) -> dict[str, dict[str, dict]]:
        """split -> class -> counts, padding share, 1–3-row share and vehicles (over all scenario folders)."""
        result: dict[str, dict[str, dict]] = {}
        for split in self.settings.all_splits:
            part = self.table.xs(split, level="split")
            for name, sub in part.groupby(level="class"):
                result.setdefault(split, {})[name] = self.summarise(sub) | {
                    "vehicles": len(vehicles.get((split, name), set()))
                }
        return result

    def class_balance(self) -> dict[str, dict[str, float | int]]:
        """split -> benign windows, attack windows and the attack share (windows and messages)."""
        result = {}
        for split in self.settings.all_splits:
            part = self.table.xs(split, level="split").groupby(level="class")[["windows", "messages"]].sum()
            benign = part.loc["Benign"] if "Benign" in part.index else pd.Series({"windows": 0, "messages": 0})
            attack = part.loc[self.settings.attack_name] if self.settings.attack_name in part.index else benign * 0
            result[split] = {
                "benign_windows": int(benign["windows"]),
                "attack_windows": int(attack["windows"]),
                "attack_share_windows": round(float(attack["windows"]) / float(part["windows"].sum()), 4),
                "attack_share_messages": round(float(attack["messages"]) / float(part["messages"].sum()), 4),
                "benign_over_attack_windows": round(float(benign["windows"]) / float(attack["windows"]), 4),
            }
        return result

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
_vehicles_by_class: dict[tuple[str, str], set[str]] = {}
for (_sp, _sc, _cl), _entry in COUNTS.kept.items():
    _vehicles_by_class.setdefault((_sp, _cl), set()).update(_entry["vehicles"])
PER_SPLIT_CLASS = REPORT.per_split_class(_vehicles_by_class)
BALANCE = REPORT.class_balance()
print(TABLE.to_string())
print()
print(PER_SPLIT.to_string())
print()
print(pd.DataFrame({(s, c): v for s, by_class in PER_SPLIT_CLASS.items() for c, v in by_class.items()}).T.to_string())
print(pd.DataFrame(BALANCE).T.to_string())
_overall = REPORT.summarise(TABLE)
print(
    f"Takeaway: {_overall['windows']:,} windows, padding {_overall['padding_share']:.1%}; train / val / test = "
    f"{int(PER_SPLIT.loc['train', 'windows']):,} / {int(PER_SPLIT.loc['val', 'windows']):,} / "
    f"{int(PER_SPLIT.loc['test', 'windows']):,} windows (benign + GridSybil)."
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
        """Mean plain and gzipped bytes per window (data + info), over all kept windows of the sample."""
        data: dict[str, list[str]] = {}
        info: dict[str, list[str]] = {}
        for result in self.files.run(cropper, windows_worker, self.sample()):
            for split, part in result.items():
                name = "all"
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
            name = "all"
            rows[split] = {
                "windows": int(row["windows"]),
                "plain_gb": row["windows"] * per_window.loc[name, "plain"] / 1e9,
                "gzip_gb": row["windows"] * per_window.loc[name, "gzip"] / 1e9,
            }
        return pd.DataFrame(rows).T


_estimator = SizeEstimator(SETTINGS, FILES)
_per_window = _estimator.bytes_per_window(LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY, NORMALISER))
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
    f"{'gzipped shards (.json.gz)' if USE_GZIP else 'plain JSON shards (the T48_benign / T32_benign layout)'}, "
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
for _result in FILES.run(LinkCropper(SETTINGS, INDEX, SPLIT, REGISTRY, NORMALISER), windows_worker, ALL_FILES):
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
            "script": "src/pipeline/all/encoder_input_T10_benign_grid.py",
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
for _reason in ("benign_attacker_sender", "attack_not_kept", "unknown_label", "empty"):
    _excluded.setdefault(_reason, {"links": 0, "messages": 0, "windows": 0, "vehicles": 0, "by_scenario_class": {}})
_excluded["_note"] = (
    "vehicles = sum over scenario folders of distinct vehicle keys; windows = how many windows the dropped links "
    "would have given"
)
_s = SETTINGS
METADATA = MetadataWriter(SETTINGS).write(
    WRITER.out_dir,
    {
        "dataset": (
            "T = 10, supervised: benign windows of all 8 scenario folders + GridSybil attack windows of the 2 GridSybil "
            "folders; train / val / test = 85 / 7.5 / 7.5 by vehicle"
        ),
        "features": list(FEATURE_NAMES),
        "max_seq_len": _s.seq_len,
        "buckets": [_s.seq_len],
        "format": "gzipped JSON (.json.gz)" if USE_GZIP else "plain JSON (the T48_benign / T32_benign layout)",
        "layout": (
            f"<split>/b{_s.seq_len:02d}/part-XXXXX{'.json.gz' if USE_GZIP else '.json'} (id, x {_s.seq_len} x 13 "
            "normalised, 4 decimals, mask; no labels) + part-XXXXX_info (same order: family, scenario, run, "
            "receiver_file, receiver, sender, sender_pseudo, link_window_index, n_messages, bucket, label (Benign 0, "
            "GridSybil 1), label_name, attack_code (0 / 16), is_attack)"
        ),
        "rules": {
            "crop": (
                f"each link cut into consecutive non-overlapping crops of at most {_s.seq_len} messages (stride "
                f"{_s.crop_stride}); the last one may be short; every crop padded to {_s.seq_len} rows with a prefix "
                f"mask; min_messages {_s.min_messages} (every message of a kept link in exactly one window)"
            ),
            "split": "⚠ RULE 3: new 85 / 7.5 / 7.5 split by physical vehicle over all 8 folders; "
            + SPLIT.report["rule"]
            + " (the same split as all/T32_benign_grid: it does not depend on T)",
            "kept": (
                f"benign links (sender code {_s.benign_code} in its scenario folder and not an attacker there by the "
                "index.json labels or the attack code of its own trace file) from all 8 folders + GridSybil links "
                f"(sender code {_s.attack_code}) of the 2 GridSybil folders, both in their vehicle's split; DataReplay / "
                "DoS attack links (codes 17-19) and unknown-label links dropped"
            ),
            "labels": (
                f"in the _info files only: label = 0 for Benign (code {_s.benign_code}), 1 for {_s.attack_name} "
                f"(code {_s.attack_code}); attack_code keeps the original code; feature shards hold no label"
            ),
            "normalisation": (
                "mean / std of the real rows of the train windows (benign + GridSybil, the supervised training set), "
                "applied to every split"
            ),
            "window_id": "<receiver_file>#<sender_pseudo>-<sender>#<window index in the link>",
        },
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(SETTINGS).items()},
        "normalisation": NORMALISER.to_dict(),
        "split": {k: v for k, v in SPLIT.report.items()},
        "attackers": REGISTRY.summary(),
        "counts_by_split": {
            split: {k: (float(v) if k in ("padding_share", "share_1_3") else int(v)) for k, v in row.items()}
            for split, row in PER_SPLIT.iterrows()
        },
        "counts_by_split_class": PER_SPLIT_CLASS,
        "class_balance": BALANCE,
        "counts_by_split_scenario_class": REPORT.per_split_scenario_class(),
        "excluded": _excluded,
        "benign_windows_with_attacker_receiver": int(COUNTS.benign_with_attacker_receiver),
        "padding": {"overall": _overall["padding_share"], "share_1_3_overall": _overall["share_1_3"]},
        "f11_note": (
            "DataReplay / DoS attack windows (mostly 1-3 rows, F11) are not included; the 1-3-row share per split x "
            "class (counts_by_split_class) shows how far window length alone separates GridSybil from benign"
        ),
        "f13_note": "GridSybil ghosts share pseudonym 1; links and vehicle keys use the true sender vehicle",
        "f1_note": SPLIT.report["f1_note"] + "; all family copies are kept and each window records its family",
        "f14_limitation": SPLIT.report["f14_limitation"],
        "index_check": "links and messages per scenario x class (kept + dropped) equal index.json counts",
        "size_bytes": OUTPUT_BYTES,
        "runtime_seconds": {"counting": round(COUNT_SECONDS, 1), "writing": round(WRITE_SECONDS, 1)},
        "shards": WRITER.shards,
        "source": {"prepared_dir": _s.prepared_dir, "scenarios": list(_s.scenarios), "index": INDEX.source},
        "provenance": MetadataWriter.provenance(),
    },
)
print(json.dumps(METADATA["counts_by_split"], indent=1))
print(json.dumps(METADATA["class_balance"], indent=1))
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
    keys, ids, vehicles, labels, messages, short = set(), [], set(), set(), 0, 0
    codes: set[int] = set()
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
        codes.add(row["attack_code"])
        assert row["label"] == int(row["attack_code"] == SETTINGS.attack_code), row["id"]
        messages += n
        short += n < SETTINGS.short_below
    return {
        "split": entry["split"],
        "keys": keys,
        "ids": ids,
        "vehicles": vehicles,
        "labels": labels,
        "codes": codes,
        "messages": messages,
        "short": short,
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
        _c["split"], {"windows": 0, "messages": 0, "short": 0, "vehicles": set(), "labels": set(), "codes": set()}
    )
    _agg["codes"] |= _c["codes"]
    _agg["windows"] += len(_c["ids"])
    _agg["messages"] += _c["messages"]
    _agg["short"] += _c["short"]
    _agg["vehicles"] |= _c["vehicles"]
    _agg["labels"] |= _c["labels"]
assert _n_ids == len(_ids_seen), f"{_n_ids - len(_ids_seen)} duplicate window ids"
for _a, _b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not (_by_split[_a]["vehicles"] & _by_split[_b]["vehicles"]), f"vehicle in {_a} and {_b}"  # RULE 3
for _split in SETTINGS.vehicle_splits:
    assert _by_split[_split]["labels"] == {0, 1}, (_split, _by_split[_split]["labels"])
    assert _by_split[_split]["codes"] == {SETTINGS.benign_code, SETTINGS.attack_code}, _split
    assert all(SPLIT.split_of[v] == _split for v in _by_split[_split]["vehicles"]), _split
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
                "codes": sorted(a["codes"]),
            }
            for s, a in _by_split.items()
        }
    ).T.to_string()
)
print(
    f"Takeaway: all checks passed: {_n_ids:,} unique windows, no vehicle in two of train / val / test, labels as "
    f"intended; total script time {time.perf_counter() - _NOTEBOOK_START:.0f} s."
)
