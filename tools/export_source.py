#!/usr/bin/env python3
"""Export a committed experiment directory, expanding shared Git links into regular files."""
import argparse
import os
from pathlib import Path
import posixpath
import subprocess
import tempfile


def export(project, destination, revision='HEAD'):
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args])

    if revision.startswith('-'):
        raise ValueError('版本号不能以 - 开头')
    tree = git('rev-parse', '--verify', revision + '^{tree}').decode().strip()
    entries = {'': ('040000', tree)}
    children = {}
    for record in git('ls-tree', '-rtz', tree).split(b'\0'):
        if record:
            header, path_bytes = record.split(b'\t', 1)
            mode, _, oid = header.decode('ascii').split()
            path = os.fsdecode(path_bytes)
            entries[path] = mode, oid
            parent, name = posixpath.split(path)
            children.setdefault(parent, []).append(name)

    def materialize(path, target, parents):
        if path in parents or path not in entries:
            raise ValueError(f'无法解析仓库中的共享路径 {path}')
        mode, oid = entries[path]
        if mode == '120000':
            link = os.fsdecode(git('cat-file', 'blob', oid))
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), link))
            materialize(resolved, target, parents | {path})
        elif mode == '040000':
            target.mkdir()
            for name in children.get(path, []):
                child = posixpath.join(path, name)
                materialize(child, target / name, parents | {path})
        elif mode in ('100644', '100755'):
            target.write_bytes(git('cat-file', 'blob', oid))
            target.chmod(int(mode[-3:], 8))
        else:
            raise ValueError(f'无法导出 {path} 的 Git 文件模式 {mode}')

    source = posixpath.normpath(Path(project).as_posix())
    if source == '.':
        source = ''
    if entries.get(source, (None,))[0] not in ('040000', '120000'):
        raise ValueError(f'找不到要导出的工程目录 {project}')
    dest = Path(destination).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise ValueError(f'目标路径已存在 {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        staged = Path(folder) / 'project'
        materialize(source, staged, set())
        if not staged.is_dir():
            raise ValueError(f'{project} 需要指向工程目录')
        staged.rename(dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', help='相对仓库根目录的实验目录，. 表示整个仓库')
    parser.add_argument('destination', help='尚不存在的目标目录')
    parser.add_argument('--revision', default='HEAD', help='待导出的 Git 提交，默认 HEAD')
    args = parser.parse_args()
    try:
        print(export(args.project, args.destination, args.revision))
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        parser.exit(1, f'导出失败：{err}\n')
