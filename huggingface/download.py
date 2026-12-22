"""Download study archives and restore their expected local paths with Python 3.11+."""

# Public dataset: https://huggingface.co/datasets/bibekgupta3333/veremi-sybil-reconstruction-study
# From the repository root, run: python3 huggingface/download.py
# No login is required. Allow about 70 GB for the archives and extracted files.
# The command verifies SHA-256 checksums and restores src/data/, src/runs/ and experiments/cache/.

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

from restore import MANIFEST, ROOT, archive_path, restore

DATASET = os.environ.get("VEREMI_DATASET", "bibekgupta3333/veremi-sybil-reconstruction-study")
REVISION = "c62a4f51edaa41063adc41941c24d6e39b778c2c"
CACHE = ROOT / ".local/hf-dataset"


def fetch(record, repo_id, revision):
    """Cache one verified archive and resume an interrupted download when supported."""
    name = record["file"]
    path = archive_path(CACHE, record)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"]:
                return
        raise ValueError(f"Existing file failed verification. Move it aside and retry: {path}")
    if not repo_id:
        raise SystemExit("Provide --repo-id OWNER/DATASET or set VEREMI_DATASET to download uncached files.")
    partial = path.with_suffix(".zip.part")
    if partial.is_symlink():
        raise ValueError(partial)
    remote = record["remote_path"]
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{remote}"
    for attempt in range(4):
        size = partial.stat().st_size if partial.exists() else 0
        if size == record["bytes"]:
            break
        request = Request(url, headers={"Range": f"bytes={size}-"} if size else {})
        try:
            with urlopen(request, timeout=120) as response:
                append = response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                    raise ValueError(f"Unexpected range for {name}")
                with partial.open("ab" if append else "wb") as stream:
                    shutil.copyfileobj(response, stream, 1024 * 1024)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    with partial.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            partial.unlink()
            raise ValueError(f"Download failed verification for {name}. Retry the command.")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", help="Names with or without .zip, default all")
    parser.add_argument("--download-only", action="store_true", help="Verify and cache without extracting")
    parser.add_argument("--repo-id", default=DATASET, help="Public Hugging Face dataset OWNER/NAME")
    parser.add_argument("--revision", default=REVISION, help="Dataset revision")
    args = parser.parse_args()
    if args.repo_id and not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+", args.repo_id):
        parser.error("Invalid dataset identifier")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.revision):
        parser.error("Invalid revision")
    records = {r["file"]: r for r in json.loads(MANIFEST.read_text())}
    names = sorted({n.removesuffix(".zip") + ".zip" for n in args.archives} or records)
    if unknown := set(names) - records.keys():
        parser.error(f"Unknown archives {sorted(unknown)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(names, 1):
        print(f"[{number}/{len(names)}] {name}", flush=True)
        fetch(records[name], args.repo_id, args.revision)
    if not args.download_only:
        needed = 0
        for name in names:
            with ZipFile(archive_path(CACHE, records[name])) as archive:
                needed += sum(item.file_size for item in archive.infolist())
        if needed > shutil.disk_usage(ROOT).free:
            parser.error(f"Extraction requires at least {needed / 1e9:.2f} GB free after download.")
    restore(CACHE, names, args.download_only)


if __name__ == "__main__":
    main()
