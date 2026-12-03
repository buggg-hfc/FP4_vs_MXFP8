"""Record the adapted benchmark code and validate the bundled numerical primitive snapshot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def source_root():
    return Path(__file__).resolve().parent / "_vendor" / "ctlab_numeric"


def verify_source():
    root = source_root()
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Bundled numerical source mismatch: {name}")
    return manifest


def numerical_source_manifest():
    payload = {"vendor": verify_source(), "adapter_sha256": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))}}
    payload["fingerprint"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload
