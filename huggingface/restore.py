"""Verify and restore selected archived inputs to a clean workspace."""

# To download and restore everything in one command, run from the repository root:
# python3 huggingface/download.py
# If the archives are already cached, run: python3 huggingface/restore.py .local/hf-dataset

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("manifest.json")


def archive_path(directory, record):
    """Read either a nested Hub snapshot or the original flat cache."""
    flat = directory / record["file"]
    nested = directory / record.get("remote_path", record["file"])
    if not nested.resolve().is_relative_to(directory.resolve()) or not flat.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Archive path escapes the dataset directory")
    return flat if flat.is_file() and not nested.exists() else nested


def restore(directory, names, check_only):
    """Validate every requested digest and destination before extracting files."""
    records = {r["file"]: r for r in json.loads(MANIFEST.read_text())}
    selected = sorted({name.removesuffix(".zip") + ".zip" for name in names} or records)
    paths = set()
    for name in selected:
        if name not in records:
            raise ValueError(f"Unknown archive {name}")
        record = records[name]
        path = archive_path(directory, record)
        with path.open("rb") as stream:
            if path.stat().st_size != record["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
        with ZipFile(path) as archive:
            if len(archive.infolist()) != record["members"]:
                raise ValueError(name)
            for entry in archive.infolist():
                dest = ROOT / entry.filename
                if not any(dest.is_relative_to(ROOT / d) for d in ("src/data", "src/runs", "experiments/cache")):
                    raise ValueError(dest)
                if dest != dest.resolve() or dest in paths or (not check_only and dest.exists()):
                    raise ValueError(f"Unsafe or existing destination {dest}")
                paths.add(dest)
    if not check_only:
        for name in selected:
            with ZipFile(archive_path(directory, records[name])) as archive:
                for entry in archive.infolist():
                    dest = ROOT / entry.filename
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with archive.open(entry) as source, dest.open("xb") as output:
                        shutil.copyfileobj(source, output)
    print("Verified" if check_only else "Restored", len(paths), "files across", len(selected), "archives")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", nargs="*", help="Archive names without .zip, defaults to all")
    parser.add_argument("--check-only", action="store_true", help="Verify without extracting")
    args = parser.parse_args()
    restore(args.directory, args.names, args.check_only)
