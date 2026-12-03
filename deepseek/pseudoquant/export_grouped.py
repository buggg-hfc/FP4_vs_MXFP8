#!/usr/bin/env python3
"""Export component-pooled forward Y, weight-gradient dW and gradient-input dY diagnostics."""
import argparse
import csv
import gzip
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
report_source = HERE/'kit'/'report'
sys.path.insert(0, str(report_source if report_source.is_dir() else HERE/'kit'/'DeepSeek_Overall_Errors_v4.pyz'))
from overall_bands import BAND_DEFINITIONS
from overall_full_bands import FULL_BAND_DEFINITIONS
from overall_input import _entries, _failed_report_scopes, _scope, layout
from overall_reduce import _Pair, _Temporal, operator_row
from overall_supplement import OutputBands, Supplement, config_signature, supplement_signature
from dy_export import iter_dy_pairs
from dy_supplement import DySupplement


DIMS = ['group', 'role', 'usage', 'run', 'boundary', 'quant_part', 'step']
COUNTS = ['component_count', 'components', 'scope_count', 'pair_records']
BAND_KEYS = list(BAND_DEFINITIONS) + list(FULL_BAND_DEFINITIONS)


def select(text, cast):
    if text is None:
        return None
    values = {cast(k.strip()) for k in text.split(',') if k.strip()}
    if not values:
        raise ValueError('筛选项不能为空')
    return values


def scopes(report, filters):
    def chosen(pos):
        return all(vals is None or item in vals for item, vals in zip(pos, filters))
    paths = sorted((report.parent/'checkpoints').glob('layer_*/rank_*/*.json.gz')) if report.name == 'report' else []
    if paths:
        for path in paths:
            pos = (int(path.parent.parent.name[6:]), int(path.parent.name[5:]), path.name[:-8])
            if not chosen(pos):
                continue
            with gzip.open(path, 'rt', encoding='utf8') as src:
                cp = json.load(src)
            if tuple(cp['scope']) != pos:
                raise ValueError(f'检查点的位置与路径冲突 {path}')
            yield pos, cp.get('signature'), cp['status'], cp['rows'] if cp['status']=='success' else []
        return
    failed = _failed_report_scopes(report)
    seen = set()
    with (report/'records.jsonl').open(encoding='utf8') as src:
        for pos, batch in groupby((json.loads(s) for s in src if s.strip()), key=_scope):
            if pos in seen:
                raise ValueError(f'records.jsonl 中的位置不连续 {pos}')
            seen.add(pos)
            if chosen(pos):
                yield pos, None, 'partial' if pos in failed else 'success', [] if pos in failed else list(batch)


class PairGroup:
    def __init__(self):
        self.scalar = _Pair()
        self.bands = OutputBands()
        self.scopes = set()
        self.n = 0

    def add(self, pos, row, ref, val, chart, extra):
        self.scalar.add(row['metrics'], ref, val, chart)
        self.bands.add(chart, extra)
        self.scopes.add(pos)
        self.n += 1

    def merge(self, item):
        self.scalar.merge(item.scalar)
        self.bands.merge(item.bands)
        self.scopes.update(item.scopes)
        self.n += item.n


def dimensions(row):
    role = row['role']
    use = {'fwd':'forward', 'wgrad':'for_dW', 'dgrad':'for_dX'}[row['direction']]
    group = 'forward' if role == 'Y' else role
    return group, role, use, row['run'], row['boundary'], row['quant_part'], row['step']


def count_fields(positions, records):
    components = sorted({p[2] for p in positions})
    return dict(scope_count=len(positions), component_count=len(components),
                components=','.join(components), pair_records=records)


def data_rows(groups):
    across_steps = defaultdict(PairGroup)
    for key, group in groups.items():
        across_steps[key[:-1]].merge(group)
    all_groups = [(key, g) for key,g in groups.items()]
    all_groups.extend((key+('all',),g) for key,g in across_steps.items())
    scalar, bands = [], []
    for key, group in sorted(all_groups, key=lambda entry:(entry[0][:-1],(1,0) if entry[0][-1]=='all' else (0,entry[0][-1]))):
        meta = dict(zip(DIMS, key), **count_fields(group.scopes, group.n))
        statistics = group.scalar.result()
        for name, moment in (('ref',group.scalar.r), ('candidate',group.scalar.v)):
            valid = bool(moment.n and moment.n == statistics.get('paired_finite_count'))
            statistics.update({name+'_mean': moment.mean if valid else None,
                               name+'_std': moment.std if valid else None,
                               name+'_rms': math.hypot(moment.mean,moment.std) if valid else None})
        scalar.append(dict(meta, **statistics))
        for family, values in group.bands.finish().items():
            for i, label in enumerate(values['labels']):
                data = {k:v[i] for k,v in values['metrics'].items()}
                bands.append(dict(meta, family=family, band=label, legacy_records=values['contributing_records'],
                                  full_records=values['full_records'], **data))
    return scalar, bands


def write_table(file, rows, basic, extra=()):
    columns = list(dict.fromkeys([*basic, *extra, *sorted({k for row in rows for k in row})]))
    with file.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export(args):
    report = layout(args.run)
    run = report.parent
    out = (args.out or report/'grouped_Y_dW_dY').resolve()
    if out in {run, report}:
        raise ValueError('请指定单独的导出目录')
    filters = (select(args.layers, int), select(args.ranks, int), select(args.components, str))
    steps, schemes = select(args.steps,int), select(args.schemes,str)
    out_full = run/'full_bands'
    dy_full = run/'dy_full_bands'
    bind = supplement_signature(out_full)
    signature = config_signature(report)
    checkpoint_sig = None
    pairs = defaultdict(PairGroup)
    temporal, temporal_scopes, temporal_counts = defaultdict(_Temporal), defaultdict(set), Counter()
    coverage = []
    n_rows = Counter()
    for pos, sig, status, rows in scopes(report, filters):
        if status == "success" and sig:
            if checkpoint_sig and checkpoint_sig != sig:
                raise ValueError(f"原检查点与所选运行的配置签名不符 {pos}")
            checkpoint_sig = sig
        if any(_scope(r) != pos for r in rows):
            raise ValueError(f'检查点中存在其他位置的记录 {pos}')
        counts = Counter()
        meta = dict(layer=pos[0], rank=pos[1], component=pos[2], status=status)
        if status == 'success':
            op_extra = Supplement(out_full, pos, sig or signature, bind)
            if op_extra.binding and bind is None:
                bind = op_extra.binding
            dy_extra = DySupplement(dy_full, pos, sig or signature)
            selected = lambda row: ((steps is None or row['step'] in steps)
                                    and (schemes is None or row['run'] in schemes))
            # All output-only supplement IDs, including dX, are matched before filtering.
            # Only the two requested output roles load chart sidecars.
            keep = []
            for row in rows:
                if row.get('role') in ('Y','dX','dW') and operator_row(row):
                    if row['kind']=='pair' and (row['role']=='dX' or not selected(row)):
                        op_extra.take(row)
                if row.get('role') in ('Y','dW') and selected(row):
                    keep.append(row)
                elif row.get('role') in ('Y','dW') and row.get('run')=='bf16' and (steps is None or row['step'] in steps):
                    keep.append(row)
            for row, ref, val, chart in _entries(keep, report, True):
                if not operator_row(row):
                    continue
                if row['kind']=='temporal':
                    key = (row['run'],row['boundary'],row['step'],tuple(row['sampled_steps']))
                    temporal[key].add(row['metrics'],None,None,None)
                    temporal_scopes[key].add(pos)
                    temporal_counts[key] += 1
                    counts['dW_temporal'] += 1
                else:
                    pairs[dimensions(row)].add(pos,row,ref,val,chart,op_extra.take(row))
                    counts[row['role']] += 1
            op_extra.check_consumed(pos)
            for row in rows:
                if row.get('role')=='dY' and row.get('kind')=='pair' and row.get('boundary')=='operand' and not selected(row):
                    dy_extra.take(row)
            for row, ref, val, chart in iter_dy_pairs(rows, report, steps=steps, schemes=schemes):
                pairs[dimensions(row)].add(pos,row,ref,val,chart,dy_extra.take(row))
                counts['dY'] += 1
            dy_extra.finish()
        coverage.append(dict(meta, **{role:counts[role] for role in ('Y','dW','dY','dW_temporal')}))
        n_rows.update(counts)
        if len(coverage)==1 or len(coverage)%10==0:
            print(f'已读 {len(coverage)} 个位置，当前 {pos}',flush=True)
    if not pairs:
        raise ValueError('所选范围没有可用的 Y、dW 或 dY 配对误差记录')
    scalar, bands = data_rows(pairs)
    sums = []
    for key, acc in sorted(temporal.items()):
        scheme,boundary,step,prefix = key
        sums.append(dict(group='dW', role='dW', usage='for_dW', run=scheme, boundary=boundary,
                         quant_part='output', step=step, sampled_steps=','.join(map(str,prefix)),
                         **count_fields(temporal_scopes[key],temporal_counts[key]), **acc.result()))
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        write_table(tmp/'metrics.csv',scalar,DIMS+COUNTS)
        write_table(tmp/'bands.csv',bands,DIMS+COUNTS+['family','band','legacy_records','full_records'],BAND_KEYS)
        write_table(tmp/'dW_temporal.csv',sums,DIMS+['sampled_steps']+COUNTS)
        write_table(tmp/'coverage.csv',coverage,['layer','rank','component','status','Y','dW','dY','dW_temporal'])
        for file in tmp.iterdir():
            os.replace(file,out/file.name)
    print(f'完成 {len(scalar)} 行总体指标、{len(bands)} 行分段指标、{len(sums)} 行 dW 累计。目录 {out}')
    print('纳入的原记录数 '+', '.join(f'{k}={n_rows[k]}' for k in ('Y','dW','dY','dW_temporal')))
    missing = [role for role in ('Y','dW','dY') if not n_rows[role]]
    if missing:
        print('所选原记录未包含 '+','.join(missing)+'，详见 coverage.csv；dY 需要原回放保存操作数量化误差。',file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path,help='原回放结果目录或 report 目录')
    parser.add_argument('--out',type=Path,help='默认 RUN/report/grouped_Y_dW_dY')
    for key in ('layers','ranks','components','steps','schemes'):
        parser.add_argument('--'+key,help='可选，逗号分隔')
    try:
        export(parser.parse_args())
    except (ValueError,RuntimeError, OSError,KeyError,EOFError) as exc:
        parser.exit(1, f'导出未完成：{exc}\n')
