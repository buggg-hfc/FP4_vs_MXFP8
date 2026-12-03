"""Stage an independent BF16 pretraining code tree with the four SFT v2 common-input shadows."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def stage(code, dest):
    code, dest = code.resolve(), dest.absolute()
    kit = Path(__file__).resolve().parent
    support = kit / 'trajectory_support'
    if dest.exists() or dest.is_symlink():
        raise ValueError(f'目标已存在，请使用新的代码目录：{dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.stage-olmoe-') as temp:
        new = Path(temp) / 'code'
        new.mkdir()
        for name in ('train.py', 'modeling.py', 'run_native.sh', 'report.py', 'status.py',
                     'prepare_data.py', 'LICENSE', 'NOTICE'):
            shutil.copy2(code / name, new / name)
        for path in sorted(code.glob('diagnostic_*.py')):
            shutil.copy2(path, new / path.name)
        for name, source in [('quant_sim', code), ('replay_v2', kit)]:
            (new / name).mkdir()
            for path in sorted((source / name).glob('*.py')):
                shutil.copy2(path, new / name / path.name)
        source_files = [new / 'train.py', new / 'modeling.py', *sorted((new / 'quant_sim').glob('*.py'))]
        hashes = {str(p.relative_to(new)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
        (new / 'native_source_hashes.json').write_text(json.dumps(hashes, indent=2), encoding='utf8')
        shutil.copy2(kit / 'replay_probe.py', new)
        shutil.copy2(support / 'diagnostic_shadow.py', new)
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(support / 'native.patch')],
                       check=True, cwd=new)
        subprocess.run(['bash', '-n', 'run_native.sh'], check=True, cwd=new)
        for path in new.rglob('*.py'):
            compile(path.read_bytes(), str(path), 'exec')
        new.rename(dest)
    print(f'已准备独立训练代码 {dest}\n在已分配的四张 B200 上运行 bash {dest}/run_native.sh train bf16。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', type=Path, required=True, help='B200 预训练项目原目录')
    parser.add_argument('--dest', type=Path, required=True, help='尚不存在的独立代码目录')
    args = parser.parse_args()
    try:
        stage(args.code, args.dest)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'准备失败：{exc}\n')
