#!/usr/bin/env python3
"""Build the portable V4 report from editable Python and HTML sources."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
# Preserve the timestamps and Unix permissions of the published V4 zipapp.
MEMBERS = {
    "__main__.py": (2026,12,3,0,56,56), "overall_bands.py": (2026,12,3,0,54,40),
    "overall_full_bands.py": (2026,12,3,0,54,38), "overall_input.py": (2026,12,3,0,53,6),
    "overall_page.html": (2026,12,3,0,56,2), "overall_png.py": (2026,12,3,0,6,26),
    "overall_reduce.py": (2026,12,3,0,8,2), "overall_supplement.py": (2026,12,3,0,56,56),
}


def build(output):
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with stage.open("wb") as stream:
            stream.write(b"#!/usr/bin/env python3\n")
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                for name, timestamp in MEMBERS.items():
                    info = ZipInfo(name, timestamp)
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    info.compress_type = ZIP_DEFLATED
                    archive.writestr(info, (HERE / "report" / name).read_bytes())
        stage.chmod(0o755)
        os.replace(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "DeepSeek_Overall_Errors_v4.pyz")
    build(parser.parse_args().out)
