"""Read the DSV41 flash dump's step/rank ZIPs without unpacking the full dataset."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

_ARCHIVE = re.compile(r"smoke_step(\d+)_rank(\d+)\.zip$", re.IGNORECASE)
_LAYER = re.compile(r"(?:^|/)step_(\d+)/rank_(\d+)/layer_(\d+)/([^/]+)$")
_ROLES = {"activation.pt": "A", "activation_grad.pt": "dA", "weights.pt": "other", "meta.json": "other"}


def classify_role(text: str) -> str:
    """Return the role for a repository filename, or an exact nested tensor label."""
    name = PurePosixPath(str(text).replace("\\", "/")).name.lower()
    if name in _ROLES:
        return _ROLES[name]
    return {"a": "A", "activation": "A", "da": "dA", "activation_grad": "dA",
            "weights": "other", "weight": "other", "w": "other", "dw": "other"}.get(name, "")


def _canonical(value):
    return str(PurePosixPath(value.replace("\\", "/")))


def _digest(value, source):
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[\da-fA-F]{64}", value):
        raise ValueError(f"Invalid sha256 in {source}")
    return value.lower()


def _load_sidecar(path):
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        return None
    try:
        with sidecar.open(encoding="utf-8-sig") as fh:
            meta = json.load(fh)
        size = meta.get("bytes")
        if size is not None and int(size) != path.stat().st_size:
            raise ValueError(f"Archive size mismatch: expected {size}, found {path.stat().st_size}. "
                             "If this is a Git LFS pointer, run git lfs pull for the dump.")
        records = {}
        for entry in meta["entries"]:
            key = _canonical(entry["path"])
            if key in records:
                raise ValueError(f"duplicate entry {key!r}")
            records[key] = (int(entry["bytes"]), _digest(entry.get("sha256"), key))
        return records
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Invalid sidecar {sidecar}: {exc}") from exc


@dataclass(frozen=True)
class Member:
    archive: Path
    member: str
    step: int
    rank: int
    layer: int | None
    size: int
    role: str
    name: str
    sha256: str | None
    meta: dict | list | None
    dtype: str | None = None
    shape: tuple | None = None
    channel_axis: int | None = None
    issue: str = ""
    crc32: int | None = None

    def as_dict(self):
        return {**asdict(self), "archive": self.archive.name}


def _archive_members(path, step, rank):
    sidecar = _load_sidecar(path)
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        with path.open("rb") as fh:
            pointer = fh.read(100).startswith(b"version https://git-lfs.github.com/spec/v1")
        raise ValueError(f"Cannot open {path}: {'Git LFS pointer, payload missing' if pointer else exc}") from exc
    with z:
        infos = [info for info in z.infolist() if not info.is_dir()]
        counts = Counter(_canonical(info.filename) for info in infos)
        if max(counts.values(), default=0) > 1:
            raise ValueError(f"Duplicate entries in {path}")
        if sidecar is not None and set(sidecar) != set(counts):
            difference = sorted(set(sidecar) ^ set(counts))
            raise ValueError(f"Sidecar and ZIP member lists disagree in {path}: {difference[:4]}")
        layer_meta = {}
        for info in infos:
            name = _canonical(info.filename)
            if sidecar is not None and sidecar[name][0] != info.file_size:
                raise ValueError(f"Sidecar and ZIP byte counts disagree for {path.name}::{name}")
            if _LAYER.search(name) and PurePosixPath(name).name == "meta.json":
                if info.file_size > 16 * 1024**2:
                    raise ValueError(f"Unexpectedly large layer metadata in {path.name}::{name}")
                raw = z.read(info)
                if sidecar is not None and sidecar[name][1] and hashlib.sha256(raw).hexdigest() != sidecar[name][1]:
                    raise ValueError(f"SHA256 mismatch: {path.name}::{name}")
                try:
                    layer_meta[str(PurePosixPath(name).parent)] = json.loads(raw.decode("utf-8-sig"))
                except (UnicodeError, ValueError) as exc:
                    raise ValueError(f"Invalid JSON {path.name}::{name}: {exc}") from exc
        for info in infos:
            name = _canonical(info.filename)
            parsed = _LAYER.search(name)
            digest = sidecar[name][1] if sidecar is not None else None
            if parsed is None:
                yield Member(path, info.filename, step, rank, None, info.file_size, "", name, digest,
                             None, issue="Unrecognized dump member path", crc32=info.CRC)
                continue
            step_in_zip, rank_in_zip, layer, basename = parsed.groups()
            if (int(step_in_zip), int(rank_in_zip)) != (step, rank):
                raise ValueError(f"Archive and member step/rank disagree: {path.name}::{name}")
            parent = PurePosixPath(name).parent
            role = _ROLES.get(basename, "")
            metadata = layer_meta.get(str(parent))
            yield Member(path, info.filename, step, rank, int(layer), info.file_size, role,
                         parent.name, digest, metadata,
                         issue="" if role else "Unrecognized dump member name", crc32=info.CRC)


def iter_members(root, *, steps=None, ranks=None):
    """Yield all regular members, including weights (role 'other'), for the selected archives."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    archives = [root] if root.is_file() else sorted(root.glob("*.zip"))
    seen = set()
    for path in archives:
        match = _ARCHIVE.fullmatch(path.name)
        if not match:
            continue
        step, rank = map(int, match.groups())
        if (steps is not None and step not in steps) or (ranks is not None and rank not in ranks):
            continue
        if (step, rank) in seen:
            raise ValueError(f"Multiple archives for step {step}, rank {rank} in {root}")
        seen.add((step, rank))
        yield from _archive_members(path, step, rank)
    if not seen:
        raise FileNotFoundError(f"No smoke_step*_rank*.zip matched in {root} for the selected steps and ranks.")


@contextmanager
def materialize(member, temp_dir=None):
    """Stage one verified payload under a private name, then delete it when the reader releases it."""
    suffix = PurePosixPath(member.member).suffix.lower()
    with tempfile.TemporaryDirectory(prefix="adump_", dir=temp_dir) as tmp:
        target = Path(tmp) / ("payload" + suffix)
        sha = hashlib.sha256() if member.sha256 else None
        with zipfile.ZipFile(member.archive) as z, z.open(member.member) as src, target.open("wb") as dst:
            while chunk := src.read(4 << 20):
                dst.write(chunk)
                if sha is not None:
                    sha.update(chunk)
        if target.stat().st_size != member.size:
            raise OSError(f"Short extraction of {member.archive.name}::{member.member}")
        if sha is not None and sha.hexdigest() != member.sha256:
            raise ValueError(f"SHA256 mismatch: {member.archive.name}::{member.member}")
        yield target
