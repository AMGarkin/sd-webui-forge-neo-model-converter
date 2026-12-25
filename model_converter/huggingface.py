"""Pinned, application-owned HF component acquisition using Hub 0.36 APIs.

The shared global HF cache is read-only to this application. Deletion is limited
to inventoried files acquired by the successful, exclusively leased job itself.
"""

from . import noop
from dataclasses import asdict
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
import time
from urllib.parse import urlparse

from .sources import safe_relative, group_files, group_source, indexed_weight_files, read_object
from .io import inspect, parse_header, unique_object, GPTQ_ACTIVATIONS_KEY
from .job_storage import JobLock

SCHEMA = 1
COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _fallback_token():
    """Use the standard Hub login only when Forge redirects an empty HF home."""
    from huggingface_hub import constants, get_token

    if (constants.ENDPOINT != "https://huggingface.co" or constants.HF_HUB_DISABLE_IMPLICIT_TOKEN
            or "HF_TOKEN_PATH" in os.environ or Path(constants.HF_HOME).name.casefold() != "diffusers"
            or get_token()):
        return None
    cache = Path(os.path.expandvars(os.getenv("XDG_CACHE_HOME", "~/.cache"))).expanduser()
    try:
        token = (cache / "huggingface" / "token").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        raise ValueError("Cannot read the standard Hugging Face login file.") from None
    if token and not token.isprintable():
        raise ValueError("Invalid standard Hugging Face login file.")
    return token or None


def _hash(value):
    """Hash a source identity or cache record."""
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def _json(path, data):
    """Write a JSON cache record atomically."""
    pending = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _read(path):
    """Read a cached JSON record when it is available."""
    return read_object(path, 100)


class SourceLease:
    """OS-held exclusive lock: termination releases it without stale-lock guessing.

    The stable lock inode is never deleted, avoiding unlock/unlink races on POSIX.
    The JSON marker is diagnostic only. Legacy opaque leases fail closed.
    """

    def __init__(self, entry, owner):
        """Open the lease guarding a Hugging Face source cache."""
        self.marker, self.owner = entry / ".lease", owner
        lock = entry / ".source-lock"
        if lock.is_symlink() or self.marker.is_symlink():
            raise ValueError("Unsafe retained source lease path")
        try:
            self.lock = JobLock(lock)
        except BlockingIOError:
            raise ValueError("Retained source is in use by another job; retry after it finishes") from None
        try:
            if self.marker.exists():
                try:
                    prior = _read(self.marker)
                except ValueError:
                    prior = {}
                if not isinstance(prior, dict) or prior.get("protocol") != "os-lock-v1":
                    raise ValueError("Legacy interrupted source lease requires inspection before removal")
            _json(self.marker, {"protocol": "os-lock-v1", "owner": owner, "pid": os.getpid()})
        except BaseException:
            self.lock.close()
            raise

    def owns(self):
        """Check whether the lease marker still identifies this owner."""
        return self.marker.exists() and _read(self.marker).get("owner") == self.owner

    def close(self):
        """Release the cache lease."""
        try:
            if self.owns():
                self.marker.unlink()
        finally:
            self.lock.close()


def _validate_repo(repo):
    """Validate a Hugging Face repository identifier."""
    from huggingface_hub.utils import validate_repo_id
    validate_repo_id(repo)
    if repo.count("/") != 1:
        raise ValueError("Enter a Hugging Face owner/repository ID")


def download_file(repo, name, commit, target, expected, emit_bytes, cancelled):
    """Download a pinned repository file into the cache."""
    import requests
    try:
        return _download_file(repo, name, commit, target, expected, emit_bytes, cancelled)
    except requests.RequestException as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        detail = f"HTTP {status}" if status else "connection/timeout error"
        # A CDN exception URL can contain signed credentials. Keep it out of both
        # the Forge console and JSON protocol; authentication remains host-owned.
        raise ValueError(f"HF download failed for {name}: {detail}. Check connectivity and existing HF access; source data was preserved for retry.") from None


def _download_file(repo, name, commit, target, expected, emit_bytes, cancelled):
    """Cancellable/resumable HTTP through public Hub 0.36 metadata/auth APIs.

    hf_hub_download in 0.36.2 has no per-file tqdm_class argument. In particular,
    snapshot_download's tqdm_class only reports file counts, not transfer bytes.
    Own the transfer instead of monkeypatching Hub globals or Xet callbacks.
    """
    from huggingface_hub import hf_hub_url, get_hf_file_metadata
    from huggingface_hub.utils import get_session, build_hf_headers
    url = hf_hub_url(repo, name, revision=commit)
    cancelled()
    token = _fallback_token()
    metadata = get_hf_file_metadata(url, timeout=10, token=token)
    if metadata.commit_hash != commit or metadata.size != expected["size"]:
        raise ValueError(f"HF file metadata revision/size mismatch: {name}")
    # Preserve interrupted bytes only in an application-owned per-entry area.
    partial_root = target.parents[len(safe_relative(name).parts) - 1] / ".downloads"
    partial_root.mkdir(exist_ok=True)
    partial = partial_root / (_hash(name) + ".incomplete")
    record = partial.with_suffix(".json")
    identity = {"repo": repo, "commit": commit, "name": name, "size": expected["size"]}
    if partial.is_symlink() or partial_root.is_symlink():
        raise ValueError("Unsafe partial download path")
    if partial.exists() and (not record.exists() or _read(record) != identity):
        raise ValueError("Partial download ownership/revision mismatch")
    _json(record, identity)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected["size"]:
        raise ValueError("Partial download is larger than its immutable source")
    headers = build_hf_headers(token=token)
    # Signed CDN locations do not need the user's HF bearer token. requests also
    # strips authorization on cross-host redirects from the authenticated Hub.
    location = metadata.location
    if urlparse(location).netloc != urlparse(url).netloc:
        headers.pop("authorization", None)
    if offset:
        headers["Range"] = f"bytes={offset}-"
    if offset < expected["size"]:
        with get_session().get(location, headers=headers, stream=True, timeout=(10, 10)) as response:
            response.raise_for_status()
            if response.status_code == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match or int(match[1]) != offset or int(match[3]) != expected["size"]:
                    raise ValueError("HF server returned an inconsistent partial response")
            elif response.status_code == 200:
                offset = 0  # Server declined resume; replace only our partial file.
            else:
                raise ValueError(f"Unexpected HF download status {response.status_code}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with partial.open("ab" if offset else "wb") as stream:
                received = offset
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    cancelled()
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > expected["size"]:
                        raise ValueError("HF response exceeds its declared size")
                    stream.write(chunk)
                    emit_bytes(received)
                stream.flush()
                os.fsync(stream.fileno())
    cancelled()
    if not partial.exists() or partial.stat().st_size != expected["size"]:
        raise ValueError(f"Incomplete HF download: {name}")
    digest = expected.get("sha256")
    if digest:
        hasher = hashlib.sha256()
        with partial.open("rb") as stream:
            while chunk := stream.read(8 * 1024**2):
                cancelled()
                hasher.update(chunk)
        if hasher.hexdigest() != digest:
            rejected = partial.with_suffix("." + uuid.uuid4().hex + ".corrupt")
            os.link(partial, rejected)
            partial.unlink()
            record.unlink()
            raise ValueError(f"HF SHA256 mismatch for {name}; retry to download again. Rejected bytes retained at {rejected}")
    # Publishing a source is also no-clobber. A pre-existing file is never adopted.
    os.link(partial, target)
    partial.unlink()
    record.unlink()
    return target


def inventory(repo, revision, cache_root, api=None):
    """Resolve one immutable commit and list isolated folder/set choices.

    An offline fallback is explicit and reported. Cached catalog data never
    substitutes a different requested revision or repository.
    """
    from huggingface_hub import HfApi
    _validate_repo(repo)
    root = Path(cache_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    catalog = root / ("catalog-" + _hash(repo + "@" + (revision or "main")) + ".json")
    try:
        info = (api or HfApi(token=_fallback_token())).model_info(repo, revision=revision or "main", files_metadata=True)
        if not COMMIT.fullmatch(info.sha or ""):
            raise ValueError("HF did not return an immutable commit")
        if COMMIT.fullmatch(revision or "") and info.sha != revision:
            raise ValueError("HF metadata commit differs from the requested immutable revision")
        files = {s.rfilename: {"size": s.size, "blob": getattr(s, "blob_id", None),
                              "sha256": getattr(getattr(s, "lfs", None), "sha256", None)}
                 for s in info.siblings}
        for name in files:
            safe_relative(name)
        result = {"schema": SCHEMA, "repo": repo, "requested_revision": revision or "main",
                  "commit": info.sha, "files": files, "offline": False}
        _json(catalog, result)
        _json(root / ("catalog-" + _hash(repo + "@" + info.sha) + ".json"),
              {**result, "requested_revision": info.sha})
    except Exception as error:
        # Only connection/offline failures may use metadata cache. Authentication,
        # nonexistent repositories/revisions and malformed metadata stay failures.
        from huggingface_hub.errors import OfflineModeIsEnabled, LocalEntryNotFoundError
        import requests
        if not isinstance(error, (requests.ConnectionError, requests.Timeout, OfflineModeIsEnabled, LocalEntryNotFoundError)):
            raise
        if not catalog.is_file():
            raise ValueError("HF is offline and no matching repository catalog is retained") from error
        result = _read(catalog)
        if result.get("repo") != repo or result.get("requested_revision") != (revision or "main"):
            raise ValueError("Cached HF catalog identity mismatch")
        result["offline"] = True
    result["sets"] = group_files(result["files"])
    return result


def select_set(catalog, component, stem):
    """Resolve the requested component set from repository metadata."""
    component = component or ""
    if component:
        safe_relative(component)
    candidates = [g for g in catalog["sets"] if g["folder"] == component]
    if stem:
        candidates = [g for g in candidates if g["stem"] == stem]
    if len(candidates) != 1:
        raise ValueError("Choose exactly one component weight set/variant; unrelated checkpoints are never combined")
    group = candidates[0]
    if group["error"]:
        raise ValueError(group["error"])
    if re.search(r"(?:^|[_.-])(?:adapter|lora|lycoris)(?:[_.-]|$)", group["stem"], re.IGNORECASE):
        raise ValueError("Adapter/LoRA weight sets are not standalone model components")
    return group


def _header_range(catalog, name, start, length, *, index=False):
    """Stream an exact Hub range, refusing whole weight responses before reading."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers, get_session
    total = catalog["files"][name]["size"]
    end = start + length - 1
    if length <= 0 or start < 0 or end >= total:
        raise ValueError("Invalid HF header range")
    url = hf_hub_url(catalog["repo"], name, revision=catalog["commit"])
    headers = {**build_hf_headers(token=_fallback_token()), "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    # Requests strips Hub authorization on cross-host CDN redirects.
    try:
        with get_session().get(url, params={"header_start": start}, headers=headers,
                               stream=True, timeout=(5, 15)) as response:
            partial = (response.status_code == 206 and
                       response.headers.get("Content-Range") == f"bytes {start}-{end}/{total}")
            if not partial and not (index and response.status_code == 200 and start == 0 and length == total):
                raise ValueError("Expected bounded response")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("Unexpected content encoding")
            raw = response.raw.read(length + 1)
    except Exception:
        # Transport errors may contain signed URLs.
        raise ValueError("HF header request failed or the server declined the exact byte range") from None
    if len(raw) != length:
        raise ValueError("Truncated or oversized HF header range")
    return raw


def remote_headers(catalog, component, stem):
    """Inspect only the selected immutable HF weight set and its optional shard index."""
    if catalog.get("offline") or not COMMIT.fullmatch(catalog["commit"]):
        raise ValueError("An online, pinned HF catalog is required")
    group = select_set(catalog, component, stem)
    names = group["files"]
    mapping = None
    budget = 100_000_000
    if group["index"]:
        name = group["index"]
        size = catalog["files"][name]["size"]
        if not 0 < size <= budget:
            raise ValueError("Invalid HF index size")
        budget -= size
        data = json.loads(_header_range(catalog, name, 0, size, index=True), object_pairs_hook=unique_object)
        if not isinstance(data, dict):
            raise ValueError("Invalid HF shard index")
        mapping = data.get("weight_map")
        names = indexed_weight_files(group, mapping)
    tensors = {}
    metadata = {}
    for name in names:
        safe_relative(name)
        total = catalog["files"][name]["size"]
        if name.endswith(".bin"):
            from .bin_weights import parse_archive
            chunks = {}

            def fetch(start, length):
                """Coalesce adjacent ZIP metadata requests within the preview budget."""
                nonlocal budget
                for pos, chunk in chunks.items():
                    if pos <= start and start + length <= pos + len(chunk):
                        return chunk[start - pos:start - pos + length]
                pos = max(0, total - 65536) if start >= total - 65536 else start
                size = min(total - pos, max(65536, start - pos + length))
                budget -= size
                if budget < 0:
                    raise ValueError("HF metadata preview limit exceeded")
                chunks[pos] = _header_range(catalog, name, pos, size)
                return chunks[pos][start - pos:start - pos + length]

            header = parse_archive(total, fetch, remote=True)
            meta = {}
        else:
            size = int.from_bytes(_header_range(catalog, name, 0, 8), "little")
            if not 2 <= size <= min(budget - 8, total - 8):
                raise ValueError("Invalid HF header size or preview limit exceeded")
            budget -= size + 8
            header, meta = parse_header(_header_range(catalog, name, 8, size), total)
        if GPTQ_ACTIVATIONS_KEY in meta or any(k in metadata and metadata[k] != v for k, v in meta.items()):
            raise ValueError("Unsupported or conflicting HF metadata")
        metadata.update(meta)
        for key, spec in header.items():
            if key in tensors or (mapping is not None and mapping.get(key) != Path(name).name):
                raise ValueError("HF tensor duplicated or assigned to the wrong shard")
            tensors[key] = {**spec, "file": name} if name.endswith(".bin") else spec
    if not tensors or (mapping is not None and mapping.keys() != tensors.keys()):
        raise ValueError("Empty or incomplete HF tensor set")
    if mapping is not None and "total_size" in data.get("metadata", {}):
        valid = {sum(s["data_offsets"][1] - s["data_offsets"][0] for s in tensors.values())}
        if name.endswith(".bin"):
            from .bin_weights import storage_size
            valid.add(storage_size(tensors))
        if any(k.endswith(".qweight") for k in tensors):
            valid.add(sum(catalog["files"][n]["size"] for n in names))
        if data["metadata"]["total_size"] not in valid:
            raise ValueError("HF shard index size mismatch")
    return tensors


def _ancestor(path):
    """Find the closest existing ancestor of a path."""
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return path


def disk_preflight(cache_dir, output, missing_bytes, source_bytes, reserve_output=True):
    """Reserve on actual filesystems, counting Windows copies and partials safely.

    Existing incomplete bytes already reduce disk free space. Reserve a full
    replacement for every incomplete file rather than assuming resumability or
    symlink privileges. The canonical writer's exact preflight still runs later.
    Before headers are local, estimate each of the two output buffers from the
    selected source size. Preserved tensors keep their dtype; they are not cast
    to float32. The exact format-aware check still runs before conversion.
    """
    requirements = {}
    for path, needed, purpose in ((cache_dir, missing_bytes, "missing source files"),
                                  (Path(output).parent, source_bytes * 2 + 64 * 1024**2 if reserve_output else 0, "estimated output and staging")):
        existing = _ancestor(path)
        device = existing.stat().st_dev
        entry = requirements.setdefault(device, {"path": str(existing), "bytes": 0, "purposes": [], "breakdown": {}})
        entry["bytes"] += needed
        entry["purposes"].append(purpose)
        entry["breakdown"][purpose] = needed
    for entry in requirements.values():
        entry["free"] = shutil.disk_usage(entry["path"]).free
        if entry["free"] < entry["bytes"]:
            breakdown = ", ".join(f"{purpose}: {size / 1024**3:.2f} GiB" for purpose, size in entry["breakdown"].items())
            raise OSError(errno.ENOSPC, f"HF preflight: {entry['bytes'] / 1024**3:.2f} GiB required on {entry['path']}; {entry['free'] / 1024**3:.2f} GiB available ({breakdown}; selected component/variant and required dependencies only)")
    return list(requirements.values())


def provenance(source):
    """Find a complete retained source record for disk-mode naming and routing."""
    path = Path(source).resolve()
    for parent in (path if path.is_dir() else path.parent, *path.parents):
        manifest = parent / "source-manifest.json"
        if manifest.is_file():
            data = _read(manifest)
            relative = path.relative_to(parent).as_posix()
            if data.get("schema") == SCHEMA and data.get("complete") and (
                    relative in data.get("files", {}) or path.is_dir() and relative == (data.get("component") or ".")):
                return {k: data[k] for k in ("repo", "commit", "component", "stem")}
    return None


@contextmanager
def local_lease(source):
    """Disk reuse participates in the same exclusive ownership lease as HF jobs."""
    path = Path(source).resolve()
    lock = None
    owner = uuid.uuid4().hex
    for parent in (path if path.is_dir() else path.parent, *path.parents):
        if (parent / "ownership.json").is_file():
            lock = SourceLease(parent, owner)
            break
    try:
        yield
    finally:
        if lock:
            lock.close()


class Acquisition:
    def __init__(self, request, emit=noop, cancelled=noop):
        """Initialize acquisition of an immutable Hugging Face source."""
        self.request, self.emit, self.cancelled = request, emit, cancelled
        self.root = Path(request.hf_cache_dir).resolve()
        self.entry = None
        self.lock = None
        self.created = False
        self.owner = uuid.uuid4().hex
        self.manifest = None

    def __enter__(self):
        """Enter the acquisition context."""
        return self

    def __exit__(self, *args):
        """Release acquired resources when acquisition exits."""
        if self.lock:
            self.lock.close()

    def _event(self, message):
        """Emit a source acquisition status event."""
        self.emit({"event": "source", "message": message})

    def prepare(self, download=True):
        """Resolve and download the files needed for the conversion."""
        from huggingface_hub import try_to_load_from_cache
        self.cancelled()
        self._event("Resolving Hugging Face component metadata")
        catalog = inventory(self.request.hf_repo, self.request.hf_revision, self.root)
        if catalog["offline"]:
            self._event("HF offline: using retained metadata for the same immutable source revision")
        group = select_set(catalog, self.request.hf_component, self.request.hf_set)
        commit = catalog["commit"]
        identity = {"repo": catalog["repo"], "commit": commit, "component": group["folder"], "stem": group["stem"]}
        self.entry = self.root / ("source-" + _hash(json.dumps(identity, sort_keys=True)))
        if self.entry.is_symlink() or (self.entry.exists() and not self.entry.is_dir()):
            raise ValueError("Invalid application cache entry")
        self.entry.mkdir(exist_ok=True)
        self.lock = SourceLease(self.entry, self.owner)
        marker = self.entry / "ownership.json"
        if marker.exists():
            owned = _read(marker)
            if owned.get("identity") != identity:
                raise ValueError("Cache ownership identity mismatch")
        else:
            # Never adopt pre-existing unowned files as converter-owned inputs.
            if any(p.name not in (".lease", ".source-lock") for p in self.entry.iterdir()):
                raise ValueError("Refusing to adopt a nonempty unowned cache directory")
            _json(marker, {"schema": SCHEMA, "owner": self.owner, "identity": identity})
            self.created = True
        old = _read(self.entry / "source-manifest.json") if (self.entry / "source-manifest.json").exists() else {}
        records = dict(old.get("files", {}))
        metadata = []
        folder = group["folder"]
        for n in (f"{folder}/config.json" if folder else "config.json", "model_index.json"):
            if n in catalog["files"] and n not in metadata:
                metadata.append(n)
        names = sorted(set(([group["index"]] if group["index"] else group["files"]) + metadata))
        # Nonstandard indexed sets must not cause a blind component-wide download.
        # Fetch the small index only after its own preflight, then validate each name.
        def local(n):
            """Resolve a repository path inside the owned local cache."""
            safe_relative(n)
            target = self.entry.joinpath(*n.split("/"))
            if not target.resolve().is_relative_to(self.entry) or any(p.is_symlink() for p in (target, *target.parents) if p != self.entry.parent):
                raise ValueError("Cache path or symlink escapes ownership boundary")
            return target
        def valid(n):
            """Check whether a retained source file is complete."""
            path = local(n)
            size = catalog["files"][n]["size"]
            record = records.get(n, {})
            if not path.is_file():
                return False
            stat = path.stat()
            return (stat.st_size == size == record.get("size") and record.get("mtime_ns") == stat.st_mtime_ns
                    and record.get("inode", stat.st_ino) == stat.st_ino)
        def sizes(selected):
            """Determine the expected sizes of the selected repository files."""
            for n in selected:
                if n not in catalog["files"] or type(catalog["files"][n].get("size")) is not int or catalog["files"][n]["size"] < 0:
                    raise ValueError(f"HF preflight cannot succeed: missing file size for {n}")
                limit = 100 * 1024**2 if n.endswith(".index.json") else 16 * 1024**2
                if n.endswith(".json") and catalog["files"][n]["size"] > limit:
                    raise ValueError(f"HF metadata file exceeds its bounded size limit: {n}")
            return sum(catalog["files"][n]["size"] for n in selected), sum(catalog["files"][n]["size"] for n in selected if not valid(n))
        selection = {}
        output_estimate = None

        def check_space():
            """Ensure the cache filesystem has space for the pending downloads."""
            total, missing = sizes(names)
            # Complete weights can use the exact canonical output plan, not a source-sized guess.
            reserve = any(n.endswith((".safetensors", ".bin")) and not valid(n) for n in names)
            return disk_preflight(self.entry, self.request.output, missing, output_estimate or total, reserve_output=reserve)
        total, missing = sizes(names)
        preflight = check_space()
        completed = sum(catalog["files"][n]["size"] for n in names if valid(n))
        source_progress = 0
        outer = self
        class Progress:
            def __init__(self, total):
                """Initialize progress accounting for a file download."""
                self.n = 0
                self.last_emit = 0
            def __enter__(self):
                """Enter the file progress context."""
                return self
            def __exit__(self, *args):
                """Finish the progress context without releasing any resources."""
                pass
            def update(self, n):
                """Report the downloaded byte count."""
                nonlocal source_progress
                outer.cancelled()
                self.n += n
                if time.monotonic() - self.last_emit < .15 and completed + self.n < total:
                    return
                self.last_emit = time.monotonic()
                source_progress = max(source_progress, min(.19, .19 * (completed + self.n) / max(total, 1)))
                outer.emit({"event": "progress", "phase": f"Downloading HF source · {(completed + self.n) / 1024**3:.2f} / {total / 1024**3:.2f} GiB",
                            "fraction": source_progress})
        def fetch(n):
            """Fetch the files missing from the source cache."""
            nonlocal completed
            self.cancelled()
            if valid(n):
                return
            target = local(n)
            if target.exists():
                raise ValueError(f"Retained cache file changed or has no ownership record; refusing to overwrite: {n}")
            self._event(f"Downloading {n} at {commit[:12]}")
            # Stage under a private name. Record the verified file identity before
            # publishing its hard link so a crash cannot leave an unowned target.
            pending = target.with_name(".converter-" + uuid.uuid4().hex + ".part")
            if pending.exists() or pending.is_symlink():
                raise FileExistsError(pending)
            try:
                transfer(n, pending)
                stat = pending.stat()
                if pending.is_symlink() or stat.st_size != catalog["files"][n]["size"]:
                    raise ValueError(f"HF download size/path mismatch: {n}")
                records[n] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                              "inode": stat.st_ino, "owner": self.owner}
                self.manifest = {"schema": SCHEMA, **identity, "files": records, "complete": False}
                _json(self.entry / "source-manifest.json", self.manifest)
                os.link(pending, target)
            finally:
                pending.unlink(missing_ok=True)
            completed += records[n]["size"]
            self.cancelled()

        def transfer(n, target):
            """Download or copy from the shared cache without changing global files."""
            cached = try_to_load_from_cache(catalog["repo"], n, revision=commit)
            if isinstance(cached, str) and Path(cached).stat().st_size == catalog["files"][n]["size"] and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with Path(cached).open("rb") as src, target.open("xb") as dst, Progress(total=catalog["files"][n]["size"]) as progress:
                    while chunk := src.read(8 * 1024**2):
                        self.cancelled()
                        dst.write(chunk)
                        digest.update(chunk)
                        progress.update(len(chunk))
                    dst.flush()
                    os.fsync(dst.fileno())
                if catalog["files"][n].get("sha256") and digest.hexdigest() != catalog["files"][n]["sha256"]:
                    raise ValueError(f"Shared HF cache checksum mismatch: {n}; global cache was not modified")
                path = target
            else:
                if catalog["offline"]:
                    raise ValueError(f"HF offline source is incomplete: {n}")
                progress = Progress(total=catalog["files"][n]["size"])
                def update_received(received):
                    """Convert cumulative download bytes to a progress increment."""
                    return progress.update(received - progress.n)

                path = Path(download_file(catalog["repo"], n, commit, target, catalog["files"][n],
                    update_received, self.cancelled))
            if path.resolve() != target.resolve():
                raise ValueError(f"HF download size/path mismatch: {n}")

        if group["index"]:
            # Inspect the index even during metadata-only preview. It is bounded
            # metadata, never weights, and its bytes were included in preflight.
            fetch(group["index"])
            mapping = _read(local(group["index"])).get("weight_map")
            indexed = indexed_weight_files(group, mapping)
            if group["index"].endswith(".bin.index.json") and self.request.removal_mode != "full":
                from .removal import filter_components
                cache = local(group["index"] + ".headers.json")
                if cache.is_file():
                    headers = _read(cache)
                elif all(valid(n) for n in indexed):
                    headers = inspect(local(group["index"]), repack=True)
                    for key, spec in headers.items():
                        spec["file"] = (folder + "/" if folder else "") + mapping[key]
                else:
                    headers = remote_headers(catalog, folder, group["stem"])
                    _json(cache, headers)
                if headers.keys() != mapping.keys() or any(
                        spec["file"] != (folder + "/" if folder else "") + mapping[key]
                        for key, spec in headers.items()):
                    raise ValueError("HF PyTorch metadata disagrees with the pinned shard index")
                kept, _ = filter_components(self.request, headers)
                required = {v["file"] for v in kept.values()}
                skipped = sorted(set(indexed) - required)
                output_estimate = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in kept.values())
                selection = {"skipped_shards": skipped, "skipped_bytes": sizes(skipped)[0],
                             "selected_weight_bytes": sizes(required)[0]}
                self._event(f"Selected {len(required)}/{len(indexed)} PyTorch shards, "
                            f"skipping {selection['skipped_bytes'] / 1024**3:.2f} GiB")
                indexed = sorted(required)
            names = sorted(set(indexed + metadata + [group["index"]]))
            total, missing = sizes(names)
            preflight = check_space()
        for n in metadata:
            fetch(n)
        config_name = f"{folder}/config.json" if folder else "config.json"
        if config_name in metadata and self.request.format != "repack":
            from .layouts import validate_config
            config = _read(local(config_name))
            validate_config(config)
            if config.get("model_type") == "gemma2" and config.get("hidden_size") == 2304:
                from .profiles import GEMMA2_TOKENIZER
                for token in ([folder + "/tokenizer.model", "tokenizer/tokenizer.model"] if folder else ["tokenizer.model"]):
                    if catalog["files"].get(token, {}).get("sha256") == GEMMA2_TOKENIZER:
                        names = sorted(set(names + [token]))
                        total, missing = sizes(names)
                        preflight = check_space()
                        break
            quant = config.get("quantization_config")
            if isinstance(quant, dict) and quant.get("quant_method") == "gptq" and self.request.format != "original":
                raise ValueError("Packed GPTQ input requires Original precision; GPTQ casting and requantization are unsupported")
            if config.get("_class_name") == "MiniMaxH3DiTModel" and config.get("audio_enabled") is False:
                if "pdd_config.json" not in catalog["files"]:
                    raise ValueError("MiniMax H3 Image requires repository pdd_config.json before weights can be downloaded")
                names=sorted(set(names+["pdd_config.json"]))
                total,missing=sizes(names)
                preflight=check_space()
                fetch("pdd_config.json")
            if config.get("_class_name") == "LTX2VideoTransformer3DModel":
                dependency_folder = str(Path(folder).parent / "connectors").replace("\\", "/").removeprefix("./")
                groups = [g for g in catalog["sets"] if g["folder"] == dependency_folder]
                if len(groups) != 1 or groups[0]["error"]:
                    raise ValueError("LTX-2 requires exactly one complete sibling connectors set at the same revision; resolve missing/ambiguous connector variants before downloading weights")
                dep = groups[0]
                dep_config = dependency_folder + "/config.json"
                if dep_config not in catalog["files"]:
                    raise ValueError("LTX-2 connectors config is missing")
                additions = [dep_config] + ([dep["index"]] if dep["index"] else dep["files"])
                names = sorted(set(names + additions))
                total, missing = sizes(names)
                preflight = check_space()
                fetch(dep_config)
                if _read(local(dep_config)).get("_class_name") != "LTX2TextConnectors":
                    raise ValueError("LTX-2 connectors class mismatch")
                if dep["index"]:
                    fetch(dep["index"])
                    index = _read(local(dep["index"])).get("weight_map")
                    indexed = indexed_weight_files(dep, index)
                    names = sorted(set(names + indexed))
                    total, missing = sizes(names)
                    preflight = check_space()
                self._event("LTX-2 dependency: including matching connectors and text projection from the same commit")
        complete = all(valid(n) for n in names)
        total, missing = sizes(names)
        if not download and not complete:
            return {"source_preflight": {**identity, **selection, "files": names, "missing_bytes": missing,
                                        "disk": preflight, "offline": catalog["offline"]},
                    "layers": [], "request": asdict(self.request),
                    "loader_notes": ["Metadata preview only. Weights are downloaded when conversion starts; no architecture/loader claim is made."]}
        if download:
            for n in names:
                fetch(n)
        handle = local(group["index"] or group["files"][0])
        inspect(handle, allow_gptq=self.request.format == "original", repack=self.request.format == "repack")
        if self.request.format != "repack" and config_name in metadata and _read(local(config_name)).get("_class_name") == "LTX2VideoTransformer3DModel":
            from .sources import ltx_connector_source
            inspect(ltx_connector_source(handle))
        self.manifest = {"schema": SCHEMA, **identity, "files": records, **selection, "complete": True}
        _json(self.entry / "source-manifest.json", self.manifest)
        self._event("HF source complete; reusing retained weights" if complete else "HF source downloaded and structurally validated")
        data = asdict(self.request)
        data.update(source=str(handle), source_kind="local", source_provenance={**identity, **selection, "offline_catalog": catalog["offline"]})
        return type(self.request)(**data)

    def cleanup_success(self):
        """Remove eligible source files after successful publication."""
        if self.request.hf_keep:
            return "retained"
        if not self.entry or not self.manifest or not self.manifest.get("complete"):
            raise ValueError("Refusing cleanup of an incomplete source")
        marker = _read(self.entry / "ownership.json")
        identity = {k: self.manifest[k] for k in ("repo", "commit", "component", "stem")}
        if marker.get("identity") != identity or not self.lock.owns() or self.entry.is_symlink():
            raise ValueError("HF cleanup ownership changed; source retained")
        owned = {n: spec for n, spec in self.manifest["files"].items() if spec.get("owner") == self.owner}
        if not owned:
            self._event("Keep source is off, but pre-existing retained inputs were preserved for safety")
            return "retained pre-existing source for safety"
        # All tensor readers have closed and the exclusive lease remains held.
        # Remove only individually inventoried downloads. Hub's entry-local
        # metadata and incomplete retry data remain. No recursive deletion occurs.
        for n, spec in owned.items():
            target = self.entry.joinpath(*safe_relative(n).parts)
            if (target.is_symlink() or not target.resolve().is_relative_to(self.entry)
                    or target.stat().st_size != spec["size"] or target.stat().st_mtime_ns != spec["mtime_ns"]
                    or target.stat().st_ino != spec["inode"]):
                raise ValueError("Unsafe HF cleanup path; source retained")
        self.manifest["complete"] = False
        _json(self.entry / "source-manifest.json", self.manifest)
        for n in owned:
            (self.entry / n).unlink()
            del self.manifest["files"][n]
        self.manifest["cleaned_after_success"] = True
        _json(self.entry / "source-manifest.json", self.manifest)
        self._event("Removed this job's application-owned source files after validated output publication")
        return "removed downloaded inputs"
