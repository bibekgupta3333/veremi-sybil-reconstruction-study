"""Build local dataset bundles from an existing experiment workspace. No network I/O."""

# To use the published dataset without rebuilding it, run from the repository root:
# python3 huggingface/download.py

import argparse
import tarfile
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def inventory(root, mix):
    """Select the study inputs and measurements, excluding exploratory runs and logs."""
    def tree(folder, pattern, dest=None):
        paths = sorted(folder.rglob(pattern))
        return [(f, (dest or folder.relative_to(root)) / f.relative_to(folder))
                for f in paths if f.is_file() and not any(x.startswith(".") for x in f.relative_to(folder).parts)]

    base = root / "src/data/encoder_input"
    for width in (5, 10, 20, 32):
        for suffix in ("benign", "benign_grid"):
            name = f"T{width}_{suffix}"
            yield name, tree(base / "all" / name, "*.json")
    for name in ("T48", "T48_benign", "T48_tvt", "T64"):
        yield name, tree(base / "benign_gridsybil" / name, "*.json")
    if mix:
        for attack in ("gridsybil", "datareplay", "dosrandom", "dosdisruptive"):
            name = "T32_mix10_" + attack
            yield name, tree(mix / attack, "*.json", Path("src/data/encoder_input/all") / name)
    yield "prepared", tree(root / "src/data/prepared_data", "*.json")
    work = root / "src/runs/paired_controls"
    files = [(work / n, (work / n).relative_to(root)) for n in
             ("paired.npz", "replay.npz", "population.json", "replay.json", "hashes.json")]
    for seed in range(3):
        folder = work / f"seed{seed}"
        receipt = json.loads((folder / "receipt.json").read_text())
        for name in [*receipt, "receipt.json"]:
            if Path(name).name != name:
                raise ValueError(name)
            path = folder / name
            if name in receipt and hashlib.sha256(path.read_bytes()).hexdigest() != receipt[name]:
                raise ValueError(path)
            files.append((path, path.relative_to(root)))
    yield "paired", files
    analysis = root / "src/runs/analysis"
    for part in ("oneclass_rescore", "other_rescore", "simple_baselines", "metrics", "length_controls"):
        yield part.split("/")[0], tree(analysis / part, "*.npz", Path("src/runs/analysis") / part)
    yield "flags", tree(analysis / "audit", "*flags*.npz", Path("src/runs/analysis/audit"))
    yield "cohort", tree(root / "experiments/cache", "*.npy")
    cache = root / "src/data/cache/all/T32_benign"
    yield "alignment", tree(cache, "ids.json") + tree(cache, "mask.npy")
    runs = root / "src/runs"
    baselines = []
    scores = []
    for folder in sorted((root / "src/runs/autoencoders").glob("*/runs")):
        if folder.parent.name == "autoencoder_overlap":
            continue
        for file, rel in tree(folder, "best.pt"):
            if file.parent.name[-5:] in [f"seed{i}" for i in range(4)] and len(file.relative_to(folder).parts) == (
                    3 if folder.parent.name == "masked_autoencoder" else 2):
                if folder.parent.name == "encoder" and file.parent.name.startswith("supervised"):
                    continue
                baselines.append((file, rel))
                for item in sorted(file.parent.iterdir()):
                    if item.suffix in {".npy", ".npz"} and item.is_file():
                        scores.append((item, rel.parent / item.name))
    yield "baseline_scores", scores
    yield "baselines", baselines
    for name in ["T32_benign"] + [f"T32_mix10_{a}" for a in
                                 ("gridsybil", "datareplay", "dosrandom", "dosdisruptive")]:
        files = []
        for seed in range(3):
            model = ("model-t32b" if name == "T32_benign" else "model-t32m10-" + name[10:]) + f"-seed{seed}"
            fit = runs / "pretraining/all" / name
            if name == "T32_benign" and seed:
                fit = fit / "vertex"
            best = fit / model / "best.pt"
            files.append((best, Path(str(best.relative_to(root)).replace("/vertex/", "/replicates/"))))
            for variant in (model, model + "-random-init"):
                ev = runs / "evaluation/all" / name / variant
                if not ev.is_dir():
                    if name == "T32_benign" or seed == 0:
                        raise FileNotFoundError(ev)
                    archives = runs / "evaluation/all/mix10-vertex-20261221"
                    archive = archives / (variant + ".tgz")
                    if hashlib.sha256(archive.read_bytes()).hexdigest() != archive.with_suffix(".sha256").read_text().strip():
                        raise ValueError(archive)
                    with tarfile.open(archive, "r|gz") as stream:
                        for member in stream:
                            path = Path(member.name)
                            if path.is_absolute() or ".." in path.parts:
                                raise ValueError(path)
                            if member.isfile() and (path.suffix in {".npz", ".npy"} or path.name == "summary.json"):
                                files.append((stream.extractfile(member).read(), ev.relative_to(root) / path))
                    continue
                files += tree(ev, "*.npz") + tree(ev, "knn_bank_rows.npy")
                files += tree(ev, "summary.json")
        yield "timesnet_" + name, files


def remote_path(name, members):
    """Group archives by their restored code paths in the public dataset."""
    folder = Path(os.path.commonpath(members))
    if name.startswith("T"):
        folder = folder.parent
    elif name.startswith("timesnet_"):
        folder /= "timesnet"
    return (folder / (name + ".zip")).as_posix()


def write_bundle(job, output):
    """Archive bytes under relative paths, stripping host metadata."""
    name, entries = job
    if not entries:
        raise ValueError(f"No input files for {name}")
    target = output / (name + ".zip")
    with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for src, dest in entries:
            entry = ZipInfo(dest.as_posix())
            entry.compress_type = ZIP_DEFLATED
            entry._compresslevel = 1
            entry.external_attr = 0o100644 << 16
            if dest.name == "summary.json":
                summary = json.loads(src if isinstance(src, bytes) else src.read_bytes())
                record = {k: summary[k] for k in ("seed", "random_init", "smoke", "metrics")}
                for key, field in [("metadata_check", "problems"), ("events", "labels_read_after_scores"),
                                   ("eval_settings", "recon_passes"), ("checkpoint", "sha256")]:
                    record[key] = {field: summary[key][field]}
                record["fits"] = {"knn": {k: summary["fits"]["knn"][k] for k in ("bank_size", "bank_seed")}}
                src = json.dumps(record, sort_keys=True).encode()
            if isinstance(src, bytes):
                archive.writestr(entry, src)
                continue
            with src.open("rb") as stream, archive.open(entry, "w", force_zip64=True) as writer:
                while block := stream.read(2**20):
                    writer.write(block)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(name, len(entries), target.stat().st_size, flush=True)
    return dict(file=target.name, sha256=digest, bytes=target.stat().st_size, members=len(entries),
                remote_path=remote_path(name, [dest for _, dest in entries]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mix", type=Path, help="Optional directory of staged Mix10 training/validation inputs")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = inventory(args.workspace.resolve(), args.mix)
        records = list(pool.map(lambda job: write_bundle(job, args.output), jobs))
    (args.output / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
