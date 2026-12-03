#!/usr/bin/env python3
"""Combine layer-partitioned v2 outputs while sharing their chart and tensor storage."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from deepseek_numeric.dashboard import render_dashboard
from deepseek_numeric.pipeline import DIMS, csv_table, js, write_text
from deepseek_numeric.runmetrics import report_records


FORMAT = 'v2-merged-layers'
COVER = ('run','step','role','phase','consumer_role','component','dtype','representation')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def inside(root, name):
    path = (root / name).resolve(strict=True)
    if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'引用超出结果目录或缺少文件 {root} / {name}')
    return path


def open_partition_csv(path):
    if path.is_file():
        return path.open(encoding='utf-8-sig',newline='')
    return gzip.open(path.with_suffix('.csv.gz'),'rt',encoding='utf-8-sig',newline='')


def combine_csv(reports, target):
    fields = {}
    for src in reports:
        with open_partition_csv(src / target.name) as f:
            fields.update(dict.fromkeys(csv.DictReader(f).fieldnames or []))
    count = 0
    counts = Counter()
    with target.open('w', encoding='utf-8-sig', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=list(fields))
        writer.writeheader()
        for src in reports:
            with open_partition_csv(src / target.name) as f:
                for row in csv.DictReader(f):
                    writer.writerow(row)
                    count += 1
                    if row.get('status'):
                        counts[row['status']] += 1
    return count, dict(counts)


def flat(record):
    head = {k:v for k,v in record.items() if k not in ('metrics','chart_js','charts','chart_keys')}
    return {**head, **record['metrics']}


def rewrite(record, report, out, staged):
    if record.get('chart_js'):
        source = inside(report,record['chart_js'])
        ident = record['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',ident) or source.suffix != '.js':
            raise ValueError(f'图表记录标识或格式异常 {ident}')
        rel = Path('charts') / (ident+'.js')
        os.link(source,staged/rel)
        record['chart_js'] = rel.as_posix()
    for key in ('latest_file','mean_file'):
        if record.get(key):
            source = inside(report.parent,record[key])
            record[key] = source.relative_to(out).as_posix()
    return record


def combine(capture, layers_dir, out, staged):
    doc = read_json(capture/'FINAL_REPORT.json')
    contract = doc['contract']
    expected = sorted(contract['layers'])
    if not expected or len(set(expected)) != len(expected):
        raise ValueError('发布清单中的层号为空或重复')
    expected_count, remainder = divmod(contract['core_pt_files'],len(expected))
    if remainder:
        raise ValueError('发布清单的文件数无法按层拆分')
    partitions = {}
    for folder in layers_dir.iterdir():
        m = re.fullmatch(r'layer_(\d+)',folder.name)
        if m and folder.is_dir():
            layer = int(m[1])
            if layer in partitions:
                raise ValueError(f'重复层目录 {layer}')
            partitions[layer] = folder.resolve()/'report'
    if set(expected)!=partitions.keys():
        raise ValueError(f'发布层号 {expected} 与结果层号 {sorted(partitions)} 不一致')

    kinds = Counter()
    ids = set()
    coverage = defaultdict(lambda: [0,0])
    counter = Counter()
    field_order = dict.fromkeys(('kind','run',*DIMS,'name','dtype','shape'))
    observed = {row['id']:row for row in report_records('FINAL_REPORT.json',doc)}
    accuracy = capture/'accuracy_result.json'
    if accuracy.is_file():
        for row in report_records(accuracy.name, read_json(accuracy)):
            observed[row['id']] = row
    by_layer = {}
    per_layer = {}
    signatures = set()
    records_file = staged/'records.jsonl'
    (staged/'charts').mkdir()
    with ExitStack() as stack:
        writer = stack.enter_context(records_file.open('w',encoding='utf-8'))
        def write(row):
            ident,kind = row['id'],row['kind']
            if ident in ids:
                raise ValueError(f'重复记录 {ident}')
            ids.add(ident)
            kinds[kind] += 1
            writer.write(js(row)+'\n')
            field_order.update(dict.fromkeys(flat(row)))
            if kind=='raw':
                qty = coverage[tuple(row.get(k) for k in COVER)]
                qty[0] += 1
                qty[1] += math.prod(row['shape'])

        for layer in expected:
            report = partitions[layer]
            lock = report.parent/'.analysis.lock'
            if lock.exists():
                fcntl.flock(stack.enter_context(lock.open()).fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
            summary = read_json(report/'summary.json')
            signatures.add(summary.get('source_signature'))
            if len(signatures)>1:
                raise ValueError('各层报告的采集或分析签名不同，请核对来源并重跑受影响层')
            filters = summary.get('filters',{})
            bins = list(map(str,filters.get('layer',[])))
            if bins and bins != [str(layer)]:
                raise ValueError(f'{report} 的层号筛选与分区不一致')
            partial = (summary['status']!='success' or summary.get('members')!=expected_count or
                       summary.get('candidate_members')!=expected_count)
            counter.update({k:summary.get(k,0) for k in
                          ('members','candidate_members','failed_members','capture_declared_skip_members')})
            per_layer[str(layer)]=summary
            by_layer[str(layer)]='partial' if partial else 'success'
            found = Counter()
            for row in rows(report/'records.jsonl'):
                kind = row['kind']
                found[kind]+=1
                if kind=='observed':
                    observed.setdefault(row['id'],row)
                    continue
                if row.get('layer')!=layer:
                    raise ValueError(f'记录 {row.get("id")} 位于错误层目录 {layer}')
                write(rewrite(row,report,out,staged))
            if found!=Counter(summary['kinds']):
                raise ValueError(f'{report} 记录数与分层摘要不一致')
        for row in observed.values():
            write(row)
        writer.flush()
        reports=[partitions[i] for i in expected]
        _, pairing=combine_csv(reports,staged/'pairing.csv')
        nissues,_=combine_csv(reports,staged/'issues.csv')
    with (staged/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(field_order))
        writer.writeheader()
        for row in rows(records_file):
            writer.writerow({k:js(v) if isinstance(v,(dict,list,tuple)) else v for k,v in flat(row).items()})
    cov=[{**dict(zip(COVER,key)),'tensors':qty[0],'elements':qty[1]} for key,qty in coverage.items()]
    csv_table(staged/'coverage.csv',cov,(*COVER,'tensors','elements'))
    render_dashboard(staged,rows(records_file))
    status='partial' if 'partial' in by_layer.values() else 'success'
    summary=dict(index_mode=FORMAT,status=status,source_signature=next(iter(signatures)),
                 expected_members=contract['core_pt_files'],
                 layer_status=by_layer,layers=per_layer,**counter,kinds=dict(kinds),issues=nissues,pairing=pairing)
    write_text(staged/'summary.json',js(summary))
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('capture-root','layers-dir','out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args=parser.parse_args()
    out=args.out.resolve()
    layers=args.layers_dir.resolve()
    if not layers.is_relative_to(out) or layers==out or layers.is_relative_to(out/'report'):
        parser.error('--layers-dir 应在 --out 下的独立子目录中，以便仿真读取结果中的相对路径')
    if out.is_relative_to(args.capture_root.resolve()):
        parser.error('--out 应在采集数据目录之外')
    out.mkdir(exist_ok=True,parents=True)
    report=out/'report'
    with (out/'.combine.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        summary_file=report/'summary.json'
        if report.exists() and any(report.iterdir()):
            if not summary_file.is_file() or read_json(summary_file).get('index_mode')!=FORMAT:
                raise ValueError(f'{report} 已包含其他分析结果，请选用独立的输出目录')
        report.mkdir(exist_ok=True)
        write_text(summary_file,js(dict(index_mode=FORMAT,status='building')))
        try:
            with tempfile.TemporaryDirectory(prefix='combine-',dir=out) as tmp:
                staged=Path(tmp)
                status=combine(args.capture_root.resolve(),layers,out,staged)
                (report/'charts').mkdir(exist_ok=True)
                for path in (staged/'charts').iterdir():
                    path.replace(report/'charts'/path.name)
                for path in staged.iterdir():
                    if path.is_file() and path.name!='summary.json':
                        path.replace(report/path.name)
                (staged/'summary.json').replace(summary_file)
        except Exception as exc:
            write_text(summary_file,js(dict(index_mode=FORMAT,status='failed',reason=str(exc))))
            raise
    print(f'{status}  {report/"index.html"}')
    return 0 if status=='success' else 3


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,TypeError,OSError,KeyError) as e:
        sys.exit(f'分层报告合并失败：{e}')
