"""Verify the project-local typing API in the parent and each torchrun worker."""
import os
from pathlib import Path
import runpy
import sys


PATCH = Path(__file__).resolve().parent
PROJECT = PATCH.parent
VENDOR = PATCH / "vendor"
TYPING_SOURCE = VENDOR / "typing-inspection-0.4.5"


def import_paths():
    from importlib.metadata import PackageNotFoundError, version
    from packaging.version import Version

    paths = [TYPING_SOURCE]
    try:
        extensions_version = Version(version("typing-extensions"))
    except PackageNotFoundError:
        extensions_version = Version("0")
    if extensions_version < Version("4.15.0"):
        paths.append(VENDOR / "typing-extensions-4.15.0")
    return [str(p) for p in paths]


def verify_typing():
    import typing

    from typing_inspection import typing_objects

    actual = Path(typing_objects.__file__).resolve()
    expected = TYPING_SOURCE / "typing_inspection" / "typing_objects.py"
    aliases = getattr(typing_objects, "DEPRECATED_ALIASES_IDS", None)
    if actual != expected or not isinstance(aliases, dict) or aliases.get(id(typing.List)) is not list:
        raise RuntimeError(f"typing-inspection 校验失败。实际来源 {actual}，期望来源 {expected}")
    return actual


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode not in {"paths", "imports", "train"}:
        raise SystemExit("expected paths, imports or train")
    paths = import_paths()
    if mode == "paths":
        print(os.pathsep.join(paths))
        return

    # Absolute paths work even when torchrun uses the worker script's directory as sys.path[0].
    sys.path[:0] = [*paths, str(PROJECT)]
    src = verify_typing()
    if mode == "imports":
        from modeling import make_config
        import deepspeed

        print(f"[workerfix-r2] 预检通过 OLMoE / DeepSpeed {deepspeed.__version__}，依赖 {src}", flush=True)
        return

    print(f"[workerfix-r2] rank={os.getenv('RANK', '?')} world={os.getenv('WORLD_SIZE', '?')} "
          f"typing_inspection={src} alias=OK", flush=True)
    train = str(PROJECT / "train.py")
    sys.argv = [train, *sys.argv[2:]]
    runpy.run_path(train, run_name="__main__")


if __name__ == "__main__":
    main()
