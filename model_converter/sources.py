"""Storage grouping, independent of architecture and transport."""

import json
from pathlib import Path, PurePosixPath
import re

SHARD = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.(?:safetensors|bin)$")


def safe_relative(value):
    """Reject Windows and POSIX traversal before touching a repository path."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Invalid repository/index path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("Repository/index path traversal is forbidden")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if any(p.endswith((".", " ")) or p.split(".")[0].upper() in reserved or any(
            ord(c) < 32 or c in '<>"|?*' for c in p) for p in path.parts):
        raise ValueError("Repository/index path is unsafe on Windows")
    return path


def group_files(names):
    """Return deterministic logical sets without opening weights or merging variants.

    Invalid/incomplete groups remain visible; selecting them gives a concrete error.
    An index is authoritative for nonstandard shard filenames.
    """
    names = sorted(set(names))
    groups = {}
    for name in names:
        safe_relative(name)
        path = PurePosixPath(name)
        if name.endswith((".safetensors.index.json", ".bin.index.json")):
            stem = path.name.removesuffix(".index.json").removesuffix(".safetensors")
            groups.setdefault((str(path.parent), stem), {"files": [], "index": None})["index"] = name
        elif name.endswith((".safetensors", ".bin")) and path.name not in ("training_args.bin", "optimizer.bin", "scheduler.bin"):
            match = SHARD.fullmatch(path.name)
            stem = (match[1] if match else path.stem) + (".bin" if path.suffix == ".bin" else "")
            groups.setdefault((str(path.parent), stem), {"files": [], "index": None})["files"].append(name)
    result = []
    for (folder, stem), group in sorted(groups.items()):
        files = group["files"]
        shards = [SHARD.fullmatch(PurePosixPath(f).name) for f in files]
        error = None
        if not group["index"] and any(shards):
            totals = {int(m[3]) for m in shards if m}
            if not all(shards) or len(totals) != 1:
                error = "Mixed single/sharded files or conflicting shard counts"
            elif not next(iter(totals)) or {int(m[2]) for m in shards} != set(range(1, next(iter(totals)) + 1)):
                error = "Incomplete shard set"
        result.append({"folder": "" if folder == "." else folder, "stem": stem,
                       **group, "error": error})
    return result


def indexed_weight_files(group, weight_map):
    """Resolve an index's exact files when multiple shard sizes share a stem."""
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Invalid HF weight_map")
    folder = group["folder"]
    suffix = ".bin" if group["index"].endswith(".bin.index.json") else ".safetensors"
    indexed = set()
    for name in weight_map.values():
        if len(safe_relative(name).parts) != 1 or not name.endswith(suffix):
            raise ValueError("HF index must reference matching weights in its own component directory")
        indexed.add(f"{folder}/{name}" if folder else name)
    if group["files"]:
        selected = group_files(indexed)
        if not indexed.issubset(group["files"]) or len(selected) != 1 or selected[0]["error"]:
            raise ValueError("HF index disagrees with the selected shard set/variant")
    return sorted(indexed)


def read_object(path, limit_mb=16):
    """Read one bounded metadata object with unique keys."""
    from .io import unique_object
    limit = limit_mb * 1024**2
    if path.stat().st_size > limit:
        raise ValueError(f"Metadata exceeds {limit_mb} MiB: {path}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"Metadata exceeds {limit_mb} MiB: {path}")
    data = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def read_index(path):
    """Validate the structure shared by discovery and shard inspection."""
    index = read_object(path, 100)
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or any(
            not key or not isinstance(value, str) or not value for key, value in mapping.items()):
        raise ValueError("Empty or invalid shard map")
    return index


def local_sets(directory, filenames=None, *, references=None):
    """Discover checkpoint sets and optionally collect their shard references."""
    directory = Path(directory).resolve(strict=True)
    if filenames is None:
        filenames = (p.name for p in directory.iterdir() if p.is_file())
    groups = group_files(n for n in filenames if n.endswith((".safetensors", ".safetensors.index.json", ".bin", ".bin.index.json")))
    referenced = references if references is not None else {}
    for group in groups:
        if group["index"]:
            try:
                mapping = read_index(directory / group["index"])["weight_map"]
            except (OSError, ValueError, RecursionError) as error:
                group["error"] = str(error)
                continue
            for name in set(mapping.values()):
                referenced.setdefault(Path(name), set()).add(group["index"])
    return [g for g in groups if g["index"] or any(Path(n) not in referenced for n in g["files"])]


def group_source(directory, group):
    """Group one selected file with the rest of its checkpoint shards."""
    if group["index"]:
        return Path(directory) / group["index"]
    if group["files"]:
        # The first shard is a stable handle, never a request to quantize one shard.
        return Path(directory) / group["files"][0]
    raise ValueError("Empty source set")


def resolve_local(source):
    """Resolve the local source and its concrete file set."""
    source = Path(source).resolve(strict=True)
    if source.is_dir():
        groups = local_sets(source)
        if len(groups) != 1:
            raise ValueError("Component directory has multiple or no weight sets; select a logical set/index explicitly")
        source = group_source(source, groups[0])
    if source.suffix not in (".safetensors", ".bin"):
        return source, None
    references = {}
    filenames = None if SHARD.fullmatch(source.name) else (
        p.name for p in source.parent.glob("*" + source.suffix + ".index.json") if p.is_file())
    groups = local_sets(source.parent, filenames, references=references)
    indexes = references.get(Path(source.name), set())
    if len(indexes) > 1:
        raise ValueError("Multiple indexes reference this shard; select an index explicitly")
    if indexes:
        return source.parent / next(iter(indexes)), None
    match = SHARD.fullmatch(source.name)
    if match:
        groups = [g for g in groups if source.name in g["files"]]
        if len(groups) != 1 or groups[0]["error"]:
            raise ValueError(groups[0]["error"] if groups else "Shard set not found")
        group = groups[0]
        return group_source(source.parent, group), [source.parent / n for n in group["files"]]
    return source, None


def component_config(source):
    """Read data only; never import repository Python or trust_remote_code."""
    source, _ = resolve_local(source)
    config_path = source.parent / "config.json"
    config = read_object(config_path) if config_path.is_file() else {}
    # model_index is evidence of the declared component class, not a key map.
    for root in (source.parent, source.parent.parent):
        index = root / "model_index.json"
        if index.is_file():
            data = read_object(index)
            entry = data.get(source.parent.name)
            if not config.get("_class_name") and isinstance(entry, list) and len(entry) == 2:
                config["_class_name"] = entry[1]
            break
    return config


def ltx_connector_source(source):
    """A declared LTX2 dependency, never a component-wide weight-file glob."""
    source, _ = resolve_local(source)
    folder = source.parent.parent / "connectors"
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("LTX-2 transformer requires the matching sibling connectors component. Retain/download transformer and connectors from the same revision; missing connector weights cannot be invented.")
    groups = local_sets(folder)
    if len(groups) != 1 or groups[0]["error"]:
        raise ValueError("LTX-2 connectors dependency needs exactly one complete weight set; resolve its variant explicitly")
    handle = group_source(folder, groups[0])
    if component_config(handle).get("_class_name") != "LTX2TextConnectors":
        raise ValueError("LTX-2 sibling connectors config must declare LTX2TextConnectors")
    return handle
