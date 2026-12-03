"""Replay the native project's low-precision GEMMs with the SFT v2 diagnostic definitions.

Keep the replay and its reports outside the original training run. Both forward and
backward for the chosen microbatch must execute inside the capture context.
"""
from pathlib import Path
import json
import os
import tempfile


def make_probe(*, device, step, plan, candidates):
    from replay_v2.detail import operator_groups
    from replay_v2.probe import ReplayProbe
    from quant_sim.quant_linear import SIMULATION_SCHEMES

    formats = tuple(candidates)
    if (not formats or len(formats) != len(set(formats)) or
            any(fmt not in SIMULATION_SCHEMES or fmt == 'bf16' for fmt in formats)):
        raise ValueError(f"Expected one or more distinct installed low-precision schemes, got {formats!r}")
    layers, experts = list(plan['layers']), list(plan['experts'])
    return ReplayProbe(candidates=formats, device=device, step=step, layers=layers, experts=experts,
                       sample_seed=plan['sample_seed'], max_elements=plan['max_elements_per_gemm'],
                       detail_groups=operator_groups(layers, experts),
                       tensor_chunk_elements=plan.get('tensor_chunk_elements', 262144))


def _run_dir(out, scheme):
    return out / 'bf16' if scheme == 'bf16' else out / 'bf16' / 'shadow' / scheme


def _write_workbook(out, step, metadata, schemes):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    from replay_v2.report import TABLES, record_operators

    book = Workbook(write_only=True)
    sheets = {}
    for name, columns in TABLES.items():
        sheet = book.create_sheet(name)
        sheet.freeze_panes = 'A2' if name == '口径' else 'E2'
        for i, label in enumerate(columns, 1):
            width = 34 if label == '运行' else 86 if label == '说明' else max(15, 2 * len(label) + 2)
            sheet.column_dimensions[get_column_letter(i)].width = width
        header = []
        for label in columns:
            cell = WriteOnlyCell(sheet, value=label)
            cell.font = Font(color='FFFFFF', bold=True)
            cell.fill = PatternFill(patternType='solid', fgColor='24516B')
            header.append(cell)
        sheet.append(header)
        sheets[name] = sheet
    notes = sheets['口径']
    notes.append(('观测', '更新后的 checkpoint 权重与固定 microbatch 组成一次独立回放。更新步标识权重版本。'))
    notes.append(('共同输入', '候选与 BF16 共用权重、路由、激活和上游梯度；Δ 为最终 BF16 回写前的候选减参考。'))
    notes.append(('逐元素统计', 'ULP、绝对误差、E[Δ]覆盖所有入样坐标，相对绝对误差和五类符号使用参考非零坐标。'))
    notes.append(('dW分段', '每个局部 dW 的入样坐标按 |参考| 排序。各段累计 E[Δ] 按坐标计权。'))
    notes.append(('张量几何', '每 rank、每次完整 GEMM 计算 α=<Y,R>/||R||² 和 ||Y−αR||/||R||。仅对有效张量取当步等权平均。'))
    notes.append(('累计口径', '此工作簿只覆盖回放采样；单个快照的累计值与该快照的汇总值一致。'))
    for key, value in metadata.items():
        notes.append((str(key), json.dumps(value, ensure_ascii=False, sort_keys=True)))
    for scheme in schemes:
        folder = _run_dir(out, scheme)
        display = 'bf16' if scheme == 'bf16' else f'bf16/shadow/{scheme}'
        def append(sheet, sampled_step, rest):
            sheets[sheet].append((display, metadata['seed'], 'bf16', sampled_step) + rest)
        record_operators(folder, {'scheme': scheme}, step, append)
    with tempfile.NamedTemporaryFile(prefix='.replay-', suffix='.xlsx', dir=out, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        book.save(tmp)
        os.replace(tmp, out / 'diagnostics.xlsx')
    finally:
        tmp.unlink(missing_ok=True)
        book.close()
    return out / 'diagnostics.xlsx'


def write_result(out, step, result, metadata):
    """Publish a complete probe result on rank zero, keeping the BF16 training run untouched."""
    from replay_v2.store import write_step

    if type(metadata.get('seed')) is not int:
        raise ValueError('metadata must include the integer training seed')
    if not result or 'bf16' not in result:
        raise ValueError('missing BF16 reference in replay result')
    for scheme, rows in result.items():
        active = {row['operation'] for row in rows if row['band'] == 'all' and row['calls'] > 0}
        if active != {'fwd', 'dgrad', 'wgrad'}:
            raise RuntimeError(f'{scheme} captured directions {sorted(active)}; expected fwd, dgrad and wgrad')
    out = Path(out)
    for scheme, rows in result.items():
        meta = {**metadata, 'scheme': scheme, 'trajectory': 'bf16', 'microbatch': 0,
                'observation': 'post_update_checkpoint_probe'}
        write_step(_run_dir(out, scheme), step, rows, metadata=meta)
    return _write_workbook(out, step, metadata, result)
