#!/usr/bin/env python3
"""将 B200 或时间累计预训练图册打包为一个可搬移的 Python 程序。"""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def export(project, destination):
    files = {
        "__main__.py": (project / "plot_pretrain.py").read_bytes(),
        "olmoe_workbook.py": (project / "olmoe_workbook.py").read_bytes(),
    }
    with ZipFile(destination, "x") as archive:
        for name, content in files.items():
            # Fix ZIP metadata so identical sources on Linux and Windows give the same file.
            member = ZipInfo(name)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(member, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="包含 plot_pretrain.py 的预训练项目目录")
    parser.add_argument("destination", type=Path, help="待创建的 .pyz 单文件路径")
    args = parser.parse_args()
    try:
        export(args.project, args.destination)
    except OSError as err:
        parser.exit(1, f"导出失败：{err}\n")
