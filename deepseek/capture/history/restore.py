"""Materialize a previous capture-tool source release into a new directory."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    releases = json.loads((root / 'history/releases.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', choices=sorted(releases))
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists() or dest.is_symlink():
        parser.error('请选择尚不存在的目标目录')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tree = Path(tmp) / 'tree'
        tree.mkdir()
        for name, location in releases[args.release].items():
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / location, target)
        tree.rename(dest)
    print(dest)


if __name__ == '__main__':
    main()
