#!/usr/bin/env python3
"""Build an offline overview from existing DeepSeek BF16 pseudoquantization results."""
import argparse
import csv
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import monotonic

from overall_input import iter_scopes, layout
from overall_reduce import OverallReducer
from overall_bands import BAND_DEFINITIONS as LEGACY_DEFINITIONS
from overall_full_bands import FULL_BAND_DEFINITIONS
from overall_supplement import OutputBands, Supplement, config_signature, supplement_signature

BAND_DEFINITIONS = {**LEGACY_DEFINITIONS, **FULL_BAND_DEFINITIONS}

ALL = '全部组件'
TAGS = ('kind', 'run', 'role', 'direction', 'included_directions', 'boundary', 'step', 'component', 'sampled_steps')
LABELS = {
    'mae':'平均绝对误差 MAE','rmse':'均方根误差 RMSE','mse':'均方误差 MSE',
    'relative_mae':'平均逐元素相对误差','rel_mean':'平均逐元素相对误差','rel_max':'最大逐元素相对误差',
    'rel_l2':'整体相对 L2','ulp_mean':'平均 BF16 ULP 误差','ulp_max':'最大 BF16 ULP 误差',
    'signed_mean':'有符号误差均值','signed_min':'有符号误差最小值','signed_max':'有符号误差最大值',
    'signed_std':'有符号误差总体标准差','abs_max':'最大绝对误差','abs_mean':'平均绝对误差',
    'variance_retention':'方差留存率','var_retention':'方差留存率','error_sum':'有符号误差总和',
    'alpha':'信号投影系数 α','orthogonal_relative_l2':'正交误差相对 L2','r_perp':'正交误差相对 L2',
    'signed_mean_over_rmse':'有符号均值 / RMSE','corr_ref_delta':'参考值与有符号误差的相关系数',
    'corr_sign_ref_delta':'参考符号与有符号误差的相关系数',
    'hist_kl':'直方图 KL（参考 ∥ 方案）','hist_kl_reverse':'直方图 KL（方案 ∥ 参考）',
    'hist_kl_jeffreys':'直方图双向 KL 之和','temporal_relative_l2':'累计张量相对 L2',
    'temporal_signal_alpha':'累计信号投影系数 α','temporal_sum_mean':'累计误差张量均值',
    'temporal_sum_min':'累计误差张量最小值','temporal_sum_max':'累计误差张量最大值',
    'temporal_sum_rms':'累计误差张量 RMS','temporal_sum_std':'累计误差张量总体标准差',
    'temporal_samples':'累计采样步数','temporal_numel':'累计张量元素数','temporal_valid_count':'累计有效坐标数',
    'temporal_excluded_count':'累计排除坐标数','paired_count':'配对元素数','paired_finite_count':'有效配对元素数',
    'rel_valid_count':'相对误差有效元素数','pair_excluded_count':'排除的配对元素数',
    'ref_zero_count':'参考为零的元素数','ref_nonzero_count':'参考非零的元素数',
    'ref_nonfinite_count':'参考非有限元素数','candidate_nonfinite_count':'方案非有限元素数',
    'ref_zero_est_nonzero_count':'参考为零且方案非零的元素数','locations':'参与统计的张量记录数',
}
SIGNS={'same_direction_shrink':'同号缩小','same_direction_equal':'同号相等','same_direction_expand':'同号放大',
       'zeroed':'非零归零','sign_flip':'符号翻转'}
for key,title in SIGNS.items():
    LABELS[key+'_rate']=title+'比例'
    LABELS[key+'_count']=title+'元素数'
for prefix,title in [('abs','绝对误差'),('rel','相对误差'),('ulp','ULP 误差')]:
    for tag,q in [('p50','50'),('p90','90'),('p99','99'),('p999','99.9')]:
        LABELS[f'location_median_{prefix}_{tag}']=f'张量内{title} P{q} 的跨张量中位数'

def definition(key):
    title=LABELS.get(key,key)
    note='按本组有效配对元素合并，结果覆盖当前选中的采集位置。'
    if key.startswith('location_median_'):
        note='先取每个张量已有的采样分位数，再对张量等权取中位数；每个张量贡献一个值。'
    elif key.startswith('temporal_'):
        note='同一位置先沿已采集步逐坐标累加，再汇总各位置的有效坐标。不同采样前缀分别计算。'
    elif key.startswith('hist_kl'):
        note='同一组内合并参考和方案各自的固定分箱计数，分别加 0.5 平滑后计算直方图 KL。'
    elif key in ('relative_mae','rel_mean','rel_max') or key.endswith('_rate'):
        note='分母使用有效且参考非零的配对元素数。'
    elif key in ('rel_l2','orthogonal_relative_l2','r_perp'):
        note='使用本组误差与参考信号的平方和计算。所需统计量不完整或分母为零时留空。'
    elif key in ('var_retention','variance_retention'):
        note='在全部有效配对元素上分别计算方案与参考的总体方差，再取比值。'
    elif key in ('rmse','mse'):
        note='先按有效配对元素数合并误差平方和，再计算本组指标。'
    return {'label':title,'note':note}

def selection(value, transform):
    if value is None:
        return None
    vals=[transform(s.strip()) for s in value.split(',') if s.strip()]
    if not vals:
        raise ValueError('筛选列表需要至少一个值')
    return set(vals)

def asset():
    file=Path(__file__).with_name('overall_page.html')
    if file.is_file():
        return file.read_text(encoding='utf8')
    return __loader__.get_data(str(file)).decode('utf8')

def expected_count(report):
    for file in (report/'summary.json',report.parent/'summary.json'):
        if file.is_file():
            with file.open(encoding='utf8') as stream:
                n=json.load(stream).get('expected_scopes')
            if isinstance(n,int) and n>=0:
                return n
    return None

def write_band_table(path, rows):
    dimensions = ['run','direction','included_directions','boundary','component','step','family','band','records','contributing_records','full_records']
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=dimensions + list(BAND_DEFINITIONS))
        writer.writeheader()
        for row in rows:
            meta = {key:row[key] for key in ('run','direction','included_directions','boundary','component','step')}
            for family, result in row['bands'].items():
                for i,label in enumerate(result['labels']):
                    values = {key:series[i] for key,series in result['metrics'].items()}
                    writer.writerow(dict(**meta, family=family, band=label,
                                         records=result['records'],
                                         contributing_records=result['contributing_records'], full_records=result['full_records'], **values))

def finish_bands(groups):
    members = defaultdict(list)
    for (scheme, direction, boundary, component, step), leaf in groups.items():
        for group_component in (component, ALL):
            for group_step in (step, 'all'):
                for group_direction in (direction, 'all'):
                    members[(scheme, group_direction, boundary, group_component, group_step)].append((direction, leaf))
    rows = []
    for (scheme, direction, boundary, component, step), leaves in members.items():
        accumulator = leaves[0][1]
        if len(leaves) > 1:
            accumulator = OutputBands()
            for _, leaf in leaves:
                accumulator.merge(leaf)
        sources = {d for d, _ in leaves}
        used = ','.join(d for d in ('fwd','dgrad','wgrad') if d in sources)
        rows.append(dict(run=scheme, direction=direction, included_directions=used, boundary=boundary,
                         component=component, step=step, bands=accumulator.finish()))
    return rows

def write_metrics(path, records, keys):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys([*TAGS,'scopes',*keys])),extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)

def run(args):
    report = layout(args.run)
    destination = args.output.resolve() if args.output is not None else report/'overall'
    if destination in (report.resolve(),report.parent.resolve()):
        raise ValueError('总体页请使用独立子目录，如 report/overall')
    groups = defaultdict(OverallReducer)
    across_steps = defaultdict(OverallReducer)
    band_groups = defaultdict(OutputBands)
    folder = args.supplement if args.supplement else report.parent/'full_bands'
    if args.supplement and not folder.is_dir():
        raise ValueError(f'找不到分段补算结果目录 {folder}')
    signature = config_signature(report) if folder.is_dir() else None
    binding = supplement_signature(folder) if folder.is_dir() else None
    matched_scopes = 0
    scopes = 0
    layers=selection(args.layers,int)
    ranks=selection(args.ranks,int)
    components=selection(args.components,str)
    start=monotonic()
    print('读取现有算子输出记录。',flush=True)
    for scope, items, original_signature in iter_scopes(args.run, charts=not args.no_kl, layers=layers, ranks=ranks, components=components, with_signature=True):
        supplement = Supplement(folder if not args.no_kl else None, scope, original_signature or signature, binding)
        if not binding and supplement.binding:
            binding = supplement.binding
        matched_scopes += int(supplement.exists)
        scopes+=1
        for record,ref_raw,val_raw,charts in items:
            folded = {**record,'step':0} if record['kind']=='pair' else None
            for group in (ALL,scope[2]):
                groups[group].add(record,ref_raw=ref_raw,candidate_raw=val_raw,charts=charts)
                if folded is not None:
                    across_steps[group].add(folded,ref_raw=ref_raw,candidate_raw=val_raw,charts=charts)
            if folded is not None and not args.no_kl:
                key = record['run'], record['direction'], record['boundary'], scope[2], record['step']
                band_groups[key].add(charts, supplement.take(record))
        supplement.check_consumed(scope)
        if scopes==1 or scopes%10==0:
            print(f'已读 {scopes} 个位置，当前 {scope}，用时 {monotonic()-start:.0f} 秒。',flush=True)
    flat=[]
    for name,reducer in groups.items():
        for record in reducer.finish(include_all_directions=True):
            flat.append({**record,'component':name})
    for name,reducer in across_steps.items():
        for record in reducer.finish(include_all_directions=True):
            flat.append({**record,'component':name,'step':'all'})
    if not flat:
        raise ValueError('当前范围没有可用的算子输出误差。请核对结果路径、检查点和筛选条件。')
    rows=[]
    for row in flat:
        meta={k:row[k] for k in (*TAGS,'scopes') if k in row}
        meta['metrics']={k:v for k,v in row.items() if k not in meta and (v is None or isinstance(v,(int,float)))}
        rows.append(meta)
    keys=sorted({k for row in rows for k in row['metrics']})
    defs={key:definition(key) for key in keys}
    coverage={'scopes':scopes,'expected':None if layers or ranks or components else expected_count(report)}
    bands = finish_bands(band_groups)
    coverage['fullScopes'] = matched_scopes
    totals = [r for r in flat if r['kind']=='pair' and r['direction']=='all'
              and r['component']==ALL and r['step']=='all']
    data={'rows':rows,'definitions':defs,'coverage':coverage,'bandRows':bands,'bandDefinitions':BAND_DEFINITIONS}
    encoded=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template=asset()
    if template.count('__OVERALL_JSON__')!=1:
        raise ValueError('总体页面模板数据位置不唯一')
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        work=Path(temp)
        write_metrics(work/'overall.csv',flat,keys)
        total_keys = ['paired_finite_count','mae','rmse','rel_l2','ulp_mean','signed_mean','variance_retention','hist_kl']
        total_keys.extend(k for k in keys if k not in total_keys and any(r.get(k) is not None for r in totals))
        write_metrics(work/'all_outputs.csv',totals,total_keys)
        (work/'index.html').write_text(template.replace('__OVERALL_JSON__',encoded),encoding='utf8')
        write_band_table(work/'small_values.csv',bands)
        for name in ('overall.csv','all_outputs.csv','small_values.csv','index.html'):
            os.replace(work/name,destination/name)
    print(f'已生成 {len(rows)} 个汇总分组，覆盖 {scopes} 个位置。\n{destination/"index.html"}\n{destination/"overall.csv"}',flush=True)
    print(f'全方向、全组件、合并采集步的指标表：{destination/"all_outputs.csv"}',flush=True)
    for row in totals:
        if row['boundary']=='raw_gemm':
            l2=row.get('rel_l2')
            value='无有效值' if l2 is None else f'{l2:.6%}'
            print(f'{row["run"]}  raw_gemm  合并方向相对 L2 = {value}',flush=True)
    if not args.no_kl:
        print(f'完整分段补算覆盖 {matched_scopes}/{scopes} 个位置。CSV {destination/"small_values.csv"}', flush=True)
    if args.png:
        from overall_png import write_pngs, write_band_pngs
        count=write_pngs(destination/'png',rows,defs,metrics=args.png_metrics)
        count+=write_band_pngs(destination/'png',bands,BAND_DEFINITIONS,metrics=args.png_metrics)
        print(f'PNG 图 {count} 张，目录 {destination/"png"}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path,help='运行结果目录，或拷出的 report 目录')
    p.add_argument('--supplement',type=Path,help='补算目录，默认自动读取原结果目录的 full_bands')
    p.add_argument('--out',dest='output',type=Path,help='默认写入 report/overall')
    p.add_argument('--layers',help='逗号分隔的层号')
    p.add_argument('--ranks',help='逗号分隔的 rank 编号')
    p.add_argument('--components',help='逗号分隔的完整组件名')
    p.add_argument('--no-kl','--skip-charts',action='store_true',help='跳过配对图表文件读取，小值分段及总体直方图 KL 随之跳过')
    p.add_argument('--png',action='store_true',help='另存总体指标 PNG，需要 matplotlib')
    p.add_argument('--png-metrics',help='PNG 指标键，逗号分隔；all 导出全部可用指标，默认导出主要指标')
    try:
        run(p.parse_args())
    except (ValueError, OSError, KeyError, ImportError) as exc:
        sys.exit(f'总体误差报告未完整生成：{exc}')

if __name__=='__main__':
    main()
