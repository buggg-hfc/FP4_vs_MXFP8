"""Continue an original native run with diagnostics while preserving checkpoint identity."""
import json
import re
from pathlib import Path


# Literal SHA-256s from the original OLMoE_0924_Native_BF16.tar.gz release
# (archive SHA-256 f94b74c7bb2a338b60fced4b1e5e85a8ae8462b962f79975ff60cbe4881f1c39).
NATIVE_V0_CODE = {
    "train.py": "01d4ac181c75ccdbbb307f3f7256d8d8242d3a8ec79b0676a8f62a025064642f",
    "modeling.py": "c4a5b04ae898c7db68536d936b756642532d879f52d24c3117c560d10a86dcf7",
    "quant_sim/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "quant_sim/quant_formats.py": "ccc038bde0c1b7d8a2ca8dbf2a5c171b3727e1bd0d220adc3d52c3590a06776e",
    "quant_sim/quant_linear.py": "23e0165145d6469cfe24b81cd483d599ac4bc3bef570b37e0b8240dcb42943de",
}

# Only the instrumented trainer and GEMM hook change in the training path.
# Pin these two individually so an edit to the optimizer, data order or quantizer
# cannot accidentally qualify as an instrumentation-only migration.
DIAGNOSTIC_RELEASE_CODE = {
    **NATIVE_V0_CODE,
    "train.py": "6a5cfb2ed27bb1e8c77bb0a7635b7ac84315c40e696e12ac890fb2a498bec570",
    "quant_sim/quant_linear.py": "df779357ee13eae86ccb515e501e774e138f2d945baa130c3f04763630fd6d7a",
}

_DIAGNOSTIC_FILE = re.compile(r"(?:diag|diagnostic)_[A-Za-z0-9_]+\.py\Z")
_SIDECAR = "diagnostic_config.json"


def _verify_v0_release(previous, current):
    from train import fingerprint

    if (previous.get("protocol") != "olmoe-0924-native-bf16-v1"
            or previous.get("precision_backend") != "native_bf16"
            or "diagnostics" in previous
            or previous.get("code_sha256") != NATIVE_V0_CODE):
        raise ValueError("run identity mismatch: the existing run is not a recognized native pre-diagnostic release")
    code = current.get("code_sha256", {})
    extra = code.keys() - DIAGNOSTIC_RELEASE_CODE.keys()
    if (any(code.get(k) != v for k, v in DIAGNOSTIC_RELEASE_CODE.items())
            or any(not _DIAGNOSTIC_FILE.fullmatch(k) for k in extra)):
        raise ValueError("run identity mismatch: training sources do not match the compatible diagnostic release")
    # Compare all other fields verbatim, including future additions, library
    # versions, optimizer, scheduler, corpus hashes, packing and topology.
    skip = {"code_sha256", "diagnostics"}
    old_training = {k: v for k, v in previous.items() if k not in skip}
    new_training = {k: v for k, v in current.items() if k not in skip}
    if fingerprint(old_training) != fingerprint(new_training):
        raise ValueError("run identity mismatch: training configuration changed since the native checkpoint")


def _metadata(current, effective):
    from train import fingerprint

    return {
        "version": 1,
        "run_hash": fingerprint(effective),
        "code_sha256": current["code_sha256"],
        "diagnostics": current["diagnostics"],
        "upgraded_from_native_v0": "diagnostics" not in effective,
    }


def _read_sidecar(path, current, effective):
    from train import fingerprint

    saved = json.loads(path.read_text(encoding="utf-8"))
    expected = _metadata(current, effective)
    start = saved.get("first_eligible_operator_update")
    if type(start) is not int or not 1 <= start <= effective["steps"] + 1:
        raise ValueError("invalid first_eligible_operator_update in diagnostic_config.json")
    if not expected["upgraded_from_native_v0"] and start != 1:
        raise ValueError("a fresh diagnostic run must start with update 1")
    expected["first_eligible_operator_update"] = start
    if fingerprint(saved) != fingerprint(expected):
        raise ValueError("diagnostic_config.json mismatch: the diagnostic settings, code or run identity changed")
    return saved


def resolve_identity(output, current_identity):
    """Return the exact identity to hash and pass to choose_resume; perform no writes."""
    from train import fingerprint

    output = Path(output)
    spec = output / "run.json"
    if not spec.is_file():
        return current_identity
    previous = json.loads(spec.read_text(encoding="utf-8"))
    if fingerprint(previous) != fingerprint(current_identity):
        _verify_v0_release(previous, current_identity)
    sidecar = output / _SIDECAR
    if sidecar.exists():
        if "diagnostics" not in current_identity:
            raise ValueError("diagnostics cannot be removed from an existing diagnostic run")
        _read_sidecar(sidecar, current_identity, previous)
    elif (next((output / "diagnostics" / "steps").glob("step-*.json.gz"), None) is not None
          or next((output / "diagnostic_kl").glob("step-*.npz"), None) is not None):
        raise ValueError("existing diagnostic samples are missing their diagnostic_config.json")
    return previous


def ensure_diagnostic_config(output, current_identity, effective_identity, resume_step):
    """Under the output lock, record the first eligible operator update exactly once.

    Call on rank 0 after choose_resume has selected the last *committed* update.
    The interval and max-step settings may further limit which updates are sampled.
    """
    from train import json_file

    if "diagnostics" not in current_identity:
        return None
    path = Path(output) / _SIDECAR
    if path.exists():
        return _read_sidecar(path, current_identity, effective_identity)
    if type(resume_step) is not int or not 0 <= resume_step <= effective_identity["steps"]:
        raise ValueError("invalid committed step for diagnostic initialization")
    record = _metadata(current_identity, effective_identity)
    if not record["upgraded_from_native_v0"] and resume_step:
        raise ValueError("existing diagnostic checkpoint is missing diagnostic_config.json")
    record["first_eligible_operator_update"] = resume_step + 1
    json_file(path, record)
    return record
