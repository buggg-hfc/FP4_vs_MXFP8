#!/usr/bin/env python3
"""Export real DeepSeek BF16 values and their provenance to a portable ZIP."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np


BASE = Path('/data/deepseek')
DEFAULT_ROOT = BASE / 'DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30'
COMPONENTS = ('attn.wq_a', 'attn.wq_b', 'ffn.experts.gate_up_proj', 'ffn.experts.down_proj')
ROLES = ('W', 'A', 'dY')


def recipient_readme(mode):
    description = (
        '各非空视图沿逻辑行优先顺序做均匀无放回标量抽样，保留已有采样值。每份数组是一维向量。'
        '可分别统计直方图、零值率、指数占比等。若想恢复逐通道或相邻元素关系，需要从原始分卷取二维切片。'
        if mode == 'existing_scalar_samples' else
        '每个非空视图独立选择一个二维窗口，保留其行列顺序。tile_origin 为窗口左上角在 source_shape 内的零基坐标。'
        'MoE 视图使用全局专家号；原载荷中的专家槽或有效行区间见 slice_axis、slice_start、slice_end。'
        'W、A、dY 的窗口独立选取，不能作为同一子矩阵乘法的对齐输入。'
    )
    expert_label = 'expert 为 null 表示非专家组件。'
    interpretation = '抽样按源视图独立进行，各专家采样量可能相同而原张量规模不同。汇总总体分布时请结合 source_numel 与采样设计。'
    if mode == 'full_shape':
        expert_label = '每个文件是一条完整消费视图。MoE 专家的全局编号和槽位顺序见 expert_global_ids。'
        description = ('shape 和 source_shape 均为归档中的完整逻辑形状。MoE 权重的第 0 轴对应专家，'
                       'MoE 的 A 和 dY 按原始行顺序保存，包括容量填充。expert_slices 列出各专家在指定轴的半开区间 [start, stop)。')
        interpretation = ('统计 MoE 的 A 或 dY 时，只取有效行，例如 values[:record["active_rows"]]。'
                          '读取单个专家时参照 expert_slices；相邻边界相等表示该专家此处获得零行。')
    return f"""# DeepSeek 真实 BF16 操作数

本包取自 BF16 训练运行同一个 step、rank、layer 的原生 BF16 捕获。每个样本都可以通过 manifest.json 的 path、record_index 和 expert 定位回源记录。

W 是权重，A 是正向输入激活，dY 是模块收到的上游梯度。W、A 取 forward 视图，dY 取 dgrad（或注意力中 dgrad_and_wgrad 共享视图）。{expert_label} 每条记录的 source_shape 和 source_numel 描述本地源视图，shape 和 numel 描述交付数组。
{description}

每个 NPY 保存小端 uint16 BF16 原始位型。还原为 FP32 时，把这 16 位放到 FP32 的高 16 位。下面的代码在解压目录中运行。

```python
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(".")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
for record in manifest["records"]:
    path = root / record["file"]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == record["sha256"]
    words = np.load(path, mmap_mode="r", allow_pickle=False)
    values = (words.astype(np.uint32) << np.uint32(16)).view(np.float32)
    print(record["component"], record["role"], record["expert"], values.shape)
```

{interpretation}
"""


def existing_samples(args, emit):
    """Read a stable quick-capture snapshot and forward the original sampled BF16 words."""
    import csv
    import json
    import math
    from pathlib import Path, PurePosixPath

    import numpy as np

    source = Path(args.from_samples).expanduser().resolve(strict=True)
    if source.name == 'samples':
        source = source.parent
    if (source / 'current').is_dir():
        source = (source / 'current').resolve(strict=True)
    summary = json.loads((source / 'manifest.json').read_text(encoding='utf-8-sig'))
    target = (args.step, args.rank, args.layer)
    recorded = (summary.get('step'), summary.get('ranks', {}).get('bf16'), summary.get('layer'))
    if recorded != target:
        raise ValueError(f'快采样包中的 BF16 step/rank/layer 为 {recorded}，本次指定 {target}。'
                         '请按 manifest.json 设置 --step、--rank 和 --layer。')
    sample_limit = summary.get('sample_count_per_source')
    if type(sample_limit) is not int or sample_limit < 1:
        raise ValueError('manifest.json 中缺少有效的 sample_count_per_source')
    roles = {'W': 'weights.pt', 'A': 'activation.pt', 'dY': 'activation_grad.pt'}
    components = {'attn.wq_a', 'attn.wq_b', 'ffn.experts.gate_up_proj', 'ffn.experts.down_proj'}
    seen_sources, seen_files = set(), set()
    counts = {(component, role): [0, 0] for component in components for role in roles}
    records = source / 'report' / 'records.jsonl'
    with records.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('run') != 'bf16' or row.get('kind') != 'raw':
                continue
            if (row.get('step'), row.get('rank'), row.get('layer')) != target:
                continue
            role, component = row.get('role'), row.get('component')
            if role not in roles or component not in components:
                continue
            if (row.get('dtype') != 'bfloat16' or row.get('representation') != 'stored_bfloat16'
                    or row.get('sample_encoding') != 'bf16_words'
                    or row.get('sampling') != 'uniform_without_replacement_source_flat_order'):
                raise ValueError(f'{component}/{role} 的原始 BF16 数据或采样元信息不符')
            phase, consumer = row.get('phase'), row.get('consumer_role')
            if (phase != ('backward' if role == 'dY' else 'forward') or
                    consumer not in ({'dgrad', 'dgrad_and_wgrad'} if role == 'dY' else {'forward'})):
                raise ValueError(f'{component}/{role} 含意外的 consumer view {phase}/{consumer}')
            logical = PurePosixPath(str(row.get('path', '')))
            expected = (f'bf16/module_dump/step_{args.step:04d}/rank_{args.rank}/'
                        f'layer_{args.layer:02d}/{component}/{roles[role]}')
            if logical.as_posix() not in (expected, 'bf16.tar.zst/' + expected):
                raise ValueError(f'样本的来源成员和记录身份不一致：{logical}')
            rel = PurePosixPath(str(row.get('sample_file', '')))
            if (len(rel.parts) != 2 or rel.parts[0] != 'samples'
                    or not rel.name.startswith('bf16_') or not rel.name.endswith('.bf16.npy')):
                raise ValueError(f'不是 samples 下的 BF16 快采样文件：{rel}')
            path = (source / rel).resolve(strict=True)
            if path.parent != (source / 'samples').resolve(strict=True) or not path.is_relative_to(source):
                raise ValueError(f'样本引用超出了快采样目录：{rel}')
            shape = row.get('source_shape')
            if not isinstance(shape, list) or not shape or not all(type(n) is int and n > 0 for n in shape):
                raise ValueError(f'原张量形状无效：{rel}')
            expected_count = min(math.prod(shape), sample_limit)
            words = np.load(path, allow_pickle=False)
            if (words.dtype != np.dtype('<u2') or words.shape != (expected_count,)
                    or row.get('shape') != [expected_count] or row.get('sample_numel') != expected_count
                    or row.get('source_numel') != math.prod(shape)):
                raise ValueError(f'抽样位型、元素数或形状与 records.jsonl 不一致：{rel}')
            expert, index = row.get('expert'), row.get('record_index')
            if (type(index) is not int or index < 0 or
                    (component.startswith('ffn.') and (type(expert) is not int or expert < 0)) or
                    (component.startswith('attn.') and expert is not None)):
                raise ValueError(f'记录索引或专家身份无效：{rel}')
            identity = (logical, index, expert)
            if identity in seen_sources or path in seen_files:
                raise ValueError(f'重复的来源或文件：{rel}')
            seen_sources.add(identity)
            seen_files.add(path)
            fields = ('run', 'step', 'rank', 'layer', 'microbatch', 'component', 'role', 'expert',
                      'phase', 'consumer_role', 'key', 'record_index', 'call_id', 'path', 'dtype',
                      'representation', 'source_shape', 'source_numel', 'sampling', 'sampling_seed',
                      'sample_numel', 'sample_encoding')
            meta = {key: row[key] for key in fields}
            meta.update(quick_record_id=row['id'], quick_sample_file=rel.as_posix(),
                        quick_seed=summary.get('seed'))
            emit(words, meta)
            count = counts[component, role]
            count[0] += 1
            count[1] += words.size

    empty = []
    coverage = source / 'coverage.csv'
    if coverage.is_file():
        visited = set()
        with coverage.open(encoding='utf-8-sig', newline='') as stream:
            for cell in csv.DictReader(stream):
                if cell['run'] != 'bf16' or tuple(int(cell[k]) for k in ('step', 'rank', 'layer')) != target:
                    continue
                key = cell['component'], cell['role']
                if key not in counts:
                    continue
                observed = [int(cell['sampled_records']), int(cell['sample_numel'])]
                if key in visited or cell['status'] != 'sampled' or counts[key] != observed:
                    raise ValueError(f'coverage.csv 中 {key} 的状态、记录数或样本元素数不符')
                visited.add(key)
                experts = json.loads(cell['empty_experts'])
                if (not isinstance(experts, list) or
                        not all(type(e) is int and e >= 0 for e in experts) or
                        (experts and not key[0].startswith('ffn.'))):
                    raise ValueError(f'coverage.csv 中 {key} 的空专家列表无效')
                empty.extend(dict(run='bf16', step=args.step, rank=args.rank, layer=args.layer,
                                  component=key[0], role=key[1], expert=e, status='empty',
                                  reason='no_active_elements') for e in experts)
        if visited != counts.keys():
            raise ValueError('coverage.csv 中缺少 BF16 组件/角色：' + str(sorted(counts.keys() - visited)))
    return empty


def _full_bf16_record(words, base, metadata, record, path, index, call, phase, usage, emit):
    """Export one complete canonical consumer payload in its saved logical orientation."""
    import math
    import numpy as np
    from deepseek_numeric.schema2_reader import _expert_ids, _expert_partition

    payload = record['payload']
    shape = list(words.shape)
    role = base['role']
    component = base['component']
    grouped = component in ('ffn.experts.gate_up_proj', 'ffn.experts.down_proj')
    expected_ndim = 3 if grouped and role == 'W' else 2
    if (words.dtype != np.dtype('<u2') or words.ndim != expected_ndim or
            list(payload['shape']) != shape):
        raise ValueError(f'{path}/records[{index}]: BF16 逻辑形状异常 {shape}')
    meta = dict(**base, expert=None, path=path, record_index=index, call_id=call,
                phase=phase, consumer_role=usage, source_shape=shape, member_shape=shape,
                source_numel=int(words.size), dtype='bfloat16', method='full_shape',
                active_shape=list(shape), active_numel=int(words.size), padding_numel=0)
    if payload.get('stride') is not None:
        stride = list(map(int, payload['stride']))
        if len(stride) != len(shape):
            raise ValueError(f'{path}/records[{index}]: stride 与逻辑形状维数不符')
        meta['source_stride_elements'] = stride
    if grouped:
        ids = _expert_ids(metadata, component)
        row_axis, spans = _expert_partition(record, role, usage, ids)
        meta.update(expert_global_ids=ids,
                    expert_slices=[dict(expert_slot=slot, expert=e, axis=ax, start=start, stop=end)
                                   for slot, (e, (ax, start, end)) in enumerate(zip(ids, spans))])
        if role == 'W':
            meta['expert_axis'] = 0
        else:
            # The partition helper interprets either cumulative group ends (0)
            # or group sizes (1). Retain both provenance and the normalized ends.
            typ = int(record['consumer']['arguments']['group_list_type'])
            ends = [end for _, _, end in spans]
            original = ends if typ == 0 else [end - start for _, start, end in spans]
            active = shape.copy()
            active[row_axis] = ends[-1]
            numel = math.prod(active)
            meta.update(token_axis=row_axis, group_list_type=typ, group_list=original,
                        group_ends=ends, active_rows=ends[-1], capacity_rows=shape[row_axis],
                        active_shape=active, active_numel=numel, padding_numel=int(words.size)-numel)
    emit(words, meta)


def _sample_bf16_member(obj, path, expected, seed, side, emit, full_shape=False):
    """Copy native two-byte words from active consumer coordinates, including NaN bit patterns."""
    import hashlib
    import json
    from collections.abc import Mapping
    import numpy as np
    from deepseek_numeric.schema2_decode import _as_typed
    from deepseek_numeric.schema2_reader import _expert_ids, _expert_partition, _identity, _int, _slice

    base, metadata = _identity(path, obj, expected)
    if any(base[key] != value for key, value in expected.items()):
        raise ValueError(f'{path}: 文件身份与所选位置不一致')
    role, component = base['role'], base['component']
    is_expert = component in ('ffn.experts.down_proj', 'ffn.experts.gate_up_proj')
    experts = _expert_ids(metadata, component) if is_expert else []
    wanted = {'dgrad', 'dgrad_and_wgrad'} if role == 'dY' else {'forward'}
    rows = obj.get('records')
    if not isinstance(rows, (list, tuple)) or not all(isinstance(r, Mapping) for r in rows):
        raise ValueError(f'{path}: 无效的 records')
    calls = set()
    empty = []
    for index, record in enumerate(rows):
        usage = record.get('consumer_role')
        if usage not in wanted:
            continue
        if record.get('skipped'):
            raise ValueError(f'{path}/records[{index}]: 选定的原始记录被标记为跳过')
        phase = record.get('phase')
        if phase != ('backward' if role == 'dY' else 'forward') or (is_expert and usage == 'dgrad_and_wgrad'):
            raise ValueError(f'{path}/records[{index}]: 不可识别的消费方向 {phase}/{usage}')
        call = _int(record.get('call_id'), 'call_id')
        if call in calls:
            raise ValueError(f'{path}: 同一 call_id={call} 的 {role} 视图重复或有歧义')
        calls.add(call)
        payload = record['payload']
        if record['scale'] is not None or str(payload['dtype']).removeprefix('torch.') != 'bfloat16':
            raise ValueError(f'{path}/records[{index}]: 需要未缩放的原生 BF16 载荷')
        words = _as_typed(payload)
        if words.dtype != np.dtype('<u2'):
            raise ValueError(f'{path}: 原始载荷未恢复为小端 BF16 位型')
        if full_shape:
            _full_bf16_record(words, base, metadata, record, path, index, call, phase, usage, emit)
            continue
        if is_expert:
            _, spans = _expert_partition(record, role, usage, experts)
            sources = ((e, _slice(words, axis, start, end, role == 'W'),
                        dict(expert_slot=j, slice_axis=axis, slice_start=start, slice_end=end))
                       for j, (e, (axis, start, end)) in enumerate(zip(experts, spans)))
        else:
            sources = [(None, words, {})]
        for expert, matrix, bounds in sources:
            if matrix.ndim != 2:
                raise ValueError(f'{path}: 预期二维消费矩阵，实际形状 {matrix.shape}')
            member_meta = dict(**base, **bounds, expert=expert, path=path, record_index=index,
                               call_id=call, phase=phase, consumer_role=usage,
                               source_shape=list(matrix.shape), member_shape=list(words.shape),
                               source_numel=int(matrix.size), dtype='bfloat16',
                               method='uniform_tile_origin', tile_origin=None)
            if not matrix.size:
                empty.append({**member_meta, 'status':'empty', 'reason':'no_active_elements'})
                continue
            key = json.dumps([seed,path,index,expert], separators=(',',':')).encode()
            local_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
            rng = np.random.Generator(np.random.PCG64(local_seed))
            height, width = (min(n,side) for n in matrix.shape)
            row = int(rng.integers(matrix.shape[0]-height+1))
            col = int(rng.integers(matrix.shape[1]-width+1))
            tile = np.array(matrix[row:row+height,col:col+width], dtype='<u2', order='C', copy=True)
            member_meta.update(tile_origin=[row,col], tile_shape=list(tile.shape), sampling_seed=local_seed)
            emit(tile, member_meta)
    if not calls:
        raise ValueError(f'{path}: 找不到 {role} 的所需原始视图')
    return empty


def direct_samples(args, emit):
    """Read 12 selected core files from the BF16 stream only. Return metadata for empty views."""
    import sys
    import tempfile
    from contextlib import closing
    from pathlib import Path

    toolkit = Path(args.toolkit).expanduser().resolve()
    if not (toolkit/'deepseek_numeric'/'ram_work.py').is_file():
        raise ValueError(f'--toolkit 应指向已解压的 DeepSeek_Online_Stats 目录：{toolkit}')
    sys.path.insert(0, str(toolkit))
    from deepseek_numeric import reader
    from deepseek_numeric.archives import stream_groups
    from deepseek_numeric.capture_index import CORE_FILES, release_report, selected_groups
    from deepseek_numeric.ram_work import check_write_space, plan_ram_work

    components = ('attn.wq_a','attn.wq_b','ffn.experts.gate_up_proj','ffn.experts.down_proj')
    root = Path(args.root).expanduser().resolve()
    release = release_report(root)
    if not release:
        raise ValueError(f'{root}: 缺少此版本的 FINAL_REPORT.json 或采集读取器签名不符')
    contract = release['contract']
    if ('bf16' not in contract['precision'] or set(components)-set(contract['modules']) or
            args.step not in contract['collected_steps'] or args.rank not in range(contract['ranks']) or
            args.layer not in contract['layers'] or args.tile <= 0):
        raise ValueError('指定的采集位置、四个组件或 tile 大小无效')
    # Opening the first BF16 volume, rather than the whole directory, skips even LFS
    # resolution for the independent MXFP8 run.
    choices = list(root.glob('bf16.tar.zst')) + list(root.glob('bf16.tar.zst.part[0-9]*'))
    if not choices:
        choices = list(root.rglob('bf16.tar.zst')) + list(root.rglob('bf16.tar.zst.part[0-9]*'))
    if not choices:
        raise FileNotFoundError(f'{root}: 找不到 bf16.tar.zst 或其分卷')
    if len({p.parent for p in choices}) != 1 or (len(choices)>1 and any(p.name=='bf16.tar.zst' for p in choices)):
        raise ValueError(f'{root}: BF16 输入存在多个来源，请指定唯一一套分卷')
    archive = min(choices)
    targets = {}
    for component in components:
        for filename, role in CORE_FILES.items():
            key = (f'bf16.tar.zst/bf16/module_dump/step_{args.step:04d}/rank_{args.rank}/'
                   f'layer_{args.layer:02d}/{component}/{filename}')
            targets[key] = dict(run='bf16', component=component, role=role, step=args.step,
                                rank=args.rank, layer=args.layer, microbatch=contract.get('microbatch',0))
    work = plan_ram_work(args.work_dir).work_dir
    seen = set()
    empty = []
    with tempfile.TemporaryDirectory(prefix='bf16-share-', dir=work) as folder:
        groups = stream_groups(archive, work_dir=folder, path_filter=targets.__contains__)
        for group in selected_groups(groups, targets):
            with closing(iter(group)) as members:
                for member in members:
                    path = member.name
                    if path in seen:
                        raise ValueError(f'重复成员 {path}')
                    seen.add(path)
                    print(f'[{len(seen)}/{len(targets)}] {path}', flush=True)
                    check_write_space(folder, member.size)
                    with member.open() as source:
                        obj = reader._load(path, source)
                        empty.extend(_sample_bf16_member(obj, path, targets[path], args.seed, args.tile, emit, args.full_shape))
                        del obj
    if seen != targets.keys():
        raise ValueError('缺少 BF16 原始成员：' + ', '.join(sorted(targets.keys()-seen)))
    return empty


def quick_snapshot(folder):
    directory = folder.expanduser().resolve(strict=True)
    if directory.name == 'samples':
        directory = directory.parent
    current = directory / 'current'
    return current.resolve(strict=True) if current.is_dir() else directory


class HashedWriter:
    """Calculate the checksum of the uncompressed NPY as it streams into ZIP."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        written = self.stream.write(data)
        self.digest.update(data)
        return written


def export(args):
    if args.from_samples:
        args.from_samples = quick_snapshot(args.from_samples)
        source_manifest = json.loads((args.from_samples/'manifest.json').read_text(encoding='utf-8-sig'))
        defaults = (source_manifest['step'], source_manifest['ranks']['bf16'], source_manifest['layer'])
        mode = 'existing_scalar_samples'
    else:
        defaults = (1, 2, 0)
        mode = 'full_shape' if args.full_shape else 'direct_matrix_tiles'
    for field, default in zip(('step', 'rank', 'layer'), defaults):
        if getattr(args, field) is None:
            setattr(args, field, default)
        if type(getattr(args, field)) is not int or getattr(args, field) < 0:
            raise ValueError(f'无效的 {field}')
    out = args.out.expanduser().absolute()
    if out.exists():
        raise FileExistsError(f'{out} 已存在，请指定新的 --out 文件名')
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    by_id = set()
    counts = collections.Counter()
    with tempfile.TemporaryDirectory(prefix='.bf16-export-', dir=out.parent) as tmp:
        pending = Path(tmp)/'bundle.zip'
        with zipfile.ZipFile(pending, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            def emit(words, meta):
                component, role, expert = meta['component'], meta['role'], meta['expert']
                if (meta['run'] != 'bf16' or component not in COMPONENTS or role not in ROLES or
                        words.dtype != np.dtype('<u2') or (not words.size and not args.full_shape)):
                    raise ValueError('导出记录身份、BF16 位型或元素数异常')
                ident = (component, role, expert, meta['record_index'])
                if ident in by_id:
                    raise ValueError(f'重复视图 {ident}')
                by_id.add(ident)
                suffix = f'expert_{expert}' if expert is not None else 'dense'
                if args.full_shape and 'expert_global_ids' in meta:
                    suffix = 'grouped'
                name = f'samples/{component}/{role}/{suffix}_record{meta["record_index"]}.bf16.npy'
                with z.open(name, 'w', force_zip64=True) as stream:
                    sink = HashedWriter(stream)
                    np.save(sink, words, allow_pickle=False)
                rows.append({**meta, 'file':name, 'shape':list(words.shape), 'numel':int(words.size),
                             'sha256':sink.digest.hexdigest()})
                counts[component, role] += 1

            empty = (existing_samples if args.from_samples else direct_samples)(args, emit)
            missing = [f'{component}/{role}' for component in COMPONENTS for role in ROLES
                       if counts[component, role] == 0]
            if missing:
                raise ValueError('缺少非空真实样本：' + ', '.join(missing))
            summary = dict(version=1, run='bf16', mode=mode, step=args.step, rank=args.rank,
                           layer=args.layer, storage='little-endian BF16 bit patterns in NPY uint16',
                           coverage={c:{r:counts[c,r] for r in ROLES} for c in COMPONENTS},
                           records=sorted(rows, key=lambda r:r['file']), empty_experts=empty or [])
            if mode == 'direct_matrix_tiles':
                summary.update(tile_side=args.tile, seed=args.seed)
            z.writestr('manifest.json',json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
            z.writestr('README.md',recipient_readme(mode))
        with zipfile.ZipFile(pending) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f'导出 ZIP 校验失败：{bad}')
        os.link(pending, out)
    print(f'{out}  |  12/12 个组件与角色组合，{len(rows)} 份数组，'
          f'{sum(r["numel"] for r in rows):,} 个 BF16 元素，ZIP {out.stat().st_size/2**20:.2f} MiB')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--from-samples', type=Path, help='已有快采样根目录、current 或 samples 目录，自动读取原运行位置')
    group.add_argument('--root', type=Path, default=DEFAULT_ROOT, help='直接读取时指定含 FINAL_REPORT.json 的采集根目录')
    p.add_argument('--out', type=Path, default=Path('deepseek_real_bf16.zip'), help='新建的交付 ZIP 文件')
    p.add_argument('--toolkit', type=Path, default=Path(__file__).resolve().parent, help='直接读取时使用的 DeepSeek_Online_Stats 目录')
    p.add_argument('--work-dir', type=Path, default=Path('/dev/shm'), help='直接读取时暂存单个原始成员的 tmpfs 目录')
    p.add_argument('--step', type=int)
    p.add_argument('--rank', type=int)
    p.add_argument('--layer', type=int)
    p.add_argument('--full-shape', action='store_true', help='保存各组件完整原始逻辑形状和 BF16 位型，包括 MoE 专家轴、分组信息和容量行')
    p.add_argument('--tile', type=int, help='从原分卷抽取的二维窗口边长，默认 256')
    p.add_argument('--seed', type=int, help='二维窗口选址的种子，默认 42')
    args = p.parse_args(argv)
    if args.full_shape and (args.from_samples or args.tile is not None or args.seed is not None):
        p.error('--full-shape 直接读取 BF16 原始分卷；请省略 --from-samples、--tile 和 --seed')
    if args.from_samples and (args.tile is not None or args.seed is not None):
        p.error('--from-samples 保留已有标量样本，--tile 和 --seed 仅用于直接读取分卷')
    args.tile = 256 if args.tile is None else args.tile
    args.seed = 42 if args.seed is None else args.seed
    if args.tile < 1 or args.seed < 0:
        p.error('--tile 需为正数，--seed 需为非负数')
    return export(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, RuntimeError, TypeError, KeyError, EOFError) as exc:
        sys.exit(f'抽取未完成：{exc}')
