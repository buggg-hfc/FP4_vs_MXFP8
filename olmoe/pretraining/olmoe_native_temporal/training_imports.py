"""Check the imports used by train.py before torchrun starts its workers."""
import argparse
import os
from pathlib import Path
import sys


MISSING_TYPING_ALIAS = 78


def compatibility_path():
    from importlib.metadata import PackageNotFoundError, version
    from packaging.version import Version

    root = Path(__file__).resolve().parent / "runtime_compat"
    paths = [root / "typing-inspection-0.4.5"]
    try:
        installed = Version(version("typing-extensions"))
    except PackageNotFoundError:
        installed = Version("0")
    if installed < Version("4.15.0"):
        paths.append(root / "typing-extensions-4.15.0")
    print(os.pathsep.join(map(str, paths)))


def training_imports():
    try:
        import deepspeed
        from modeling import make_config
    except Exception as exc:
        cause = exc
        while cause is not None:
            if (isinstance(cause, AttributeError)
                    and getattr(cause, "name", None) == "DEPRECATED_ALIASES_IDS"
                    and getattr(getattr(cause, "obj", None), "__name__", None)
                    == "typing_inspection.typing_objects"):
                module = cause.obj
                print(f"Pydantic 需要的 DEPRECATED_ALIASES_IDS 在 {module.__file__} 中缺失。",
                      file=sys.stderr)
                return MISSING_TYPING_ALIAS
            cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)
        raise
    loaded = sys.modules.get("typing_inspection.typing_objects")
    detail = f"；typing_inspection 来源 {loaded.__file__}" if loaded else ""
    print(f"单进程导入通过：DeepSpeed {deepspeed.__version__}、OLMoE{detail}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compat-path", action="store_true")
    if parser.parse_args().compat_path:
        compatibility_path()
    else:
        sys.exit(training_imports())
