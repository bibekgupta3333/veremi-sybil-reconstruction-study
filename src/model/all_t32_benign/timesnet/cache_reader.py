"""Read-only interface to optional feature caches."""
import dataclasses
from pathlib import Path

from .base_data import file_sha256


class CacheError(ValueError):
    """The cache is missing, stale, or does not match its source shards."""


@dataclasses.dataclass(frozen=True)
class SplitFiles:
    """The four files of one cached split.

    Attributes:
        root: `<cache_dir>/<split>` folder.
    """

    root: Path

    NAMES = ("x.npy", "mask.npy", "ids.json", "manifest.json")

    @property
    def x(self) -> Path:
        return self.root / "x.npy"

    @property
    def mask(self) -> Path:
        return self.root / "mask.npy"

    @property
    def ids(self) -> Path:
        return self.root / "ids.json"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    def complete(self) -> bool:
        """True if all four files exist."""
        return all((self.root / name).is_file() for name in self.NAMES)
