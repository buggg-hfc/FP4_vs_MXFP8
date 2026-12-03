#!/usr/bin/env python3
"""One-pass, parallel raw operand analysis of the BF16 stream in the DeepSeek capture."""
import argparse
from contextlib import closing
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys
import tempfile
import time
import zlib

BASE = Path('/data/deepseek')
CAPTURE = BASE/'DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30'
CONFIG = dict(chunk_size=262144, sample_size=131072, seed=42)
GIB = 1 << 30


def bf_archive(root):
    def matches(base, recursive):
        glob = base.rglob if recursive else base.glob
        return [p for pattern in ('bf16.tar.zst','bf16.tar.zst.part[0-9]*') for p in glob(pattern) if p.is_file()]
    parts = matches(root,False) or matches(root,True)
    if not parts:
        raise ValueError(f'{root} 下找不到 BF16 分卷')
    if len({p.parent for p in parts}) != 1 or (len(parts)>1 and any(p.name=='bf16.tar.zst' for p in parts)):
        raise ValueError('存在多个 BF16 归档来源，请选择只含一套 BF16 数据的采集目录')
    return min(parts)


def open_contract(root):
    from deepseek_numeric.capture_index import CORE_FILES, READER_SHA256
    release = json.loads((root/'FINAL_REPORT.json').read_text(encoding='utf-8-sig'))
    if release.get('collection',{}).get('bf16',{}).get('reader_sha256') != READER_SHA256:
        raise ValueError('不能识别采集清单中的 BF16 Schema 2 读取器')
    contract = release['contract']
    expected = {f'bf16.tar.zst/bf16/module_dump/step_{s:04d}/rank_{r}/layer_{l:02d}/{c}/{f}'
                for s in contract['collected_steps'] for r in range(contract['ranks'])
                for l in contract['layers'] for c in contract['modules'] for f in CORE_FILES}
    if not expected or 'bf16' not in contract['precision']:
        raise ValueError('清单缺少有效的 BF16 采集范围')
    return release, expected


def checkpoint_valid(report, path, rows, stamps):
    if any(r.get('kind')!='raw' or r.get('run')!='bf16' or r.get('path')!=path for r in rows):
        return False
    if len(stamps)!=len(rows):
        return False
    for r,stamp in zip(rows,stamps):
        if not r.get('chart_js'):
            if stamp is not None:
                return False
            continue
        ref = Path(r['chart_js'])
        if ref != Path('charts')/(r['id']+'.js'):
            return False
        info = (report/ref).stat()
        if [info.st_size,info.st_mtime_ns] != stamp:
            return False
    return True


def read_checkpoints(db,report,expected):
    records, issues = {}, {}
    for path, data in db.execute('SELECT path,payload FROM members'):
        if path not in expected:
            continue
        try:
            rows, notes, stamps = json.loads(zlib.decompress(data))
            if checkpoint_valid(report, path, rows, stamps):
                records[path], issues[path] = rows, notes
        except (OSError, KeyError, TypeError, ValueError, zlib.error):
            continue
    return records,issues


def save_checkpoint(db,report,path,rows,issues):
    stamps = []
    for row in rows:
        stamp = None
        if row.get('chart_js'):
            st = (report/row['chart_js']).stat()
            stamp = [st.st_size,st.st_mtime_ns]
        stamps.append(stamp)
    data = json.dumps([rows,issues,stamps],ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    db.execute('INSERT OR REPLACE INTO members(path,payload) VALUES(?,?)',(path,zlib.compress(data,3)))
    db.commit()


def run(args, work, workers, release, expected):
    from deepseek_numeric.archives import source_signature
    from deepseek_numeric.pipeline import digest, js, write_text
    from deepseek_numeric.runmetrics import report_records
    out,root = args.out,args.root
    source = bf_archive(root)
    numeric_dir=args.toolkit/'deepseek_numeric'
    code = hashlib.sha256(inspect.getsource(_bf16_raw_member).encode())
    for name in ('rawstats','reader','schema2_reader','schema2_decode','decoder'):
        code.update((numeric_dir/(name+'.py')).read_bytes())
    signature = digest('bf16-only-raw-v1',source_signature(source),release['contract'],CONFIG,code.hexdigest())
    config = dict(mode='bf16-only-raw',root=str(root),signature=signature,stats=CONFIG)
    config_file = out/'configuration.json'
    if config_file.exists():
        if json.loads(config_file.read_text()) != config:
            raise ValueError('输出目录属于其他采集或分析版本，请指定新的 --out')
    elif any(p.name != '.bf16-only.lock' for p in out.iterdir()):
        raise ValueError('请选择新的输出目录，或复用本入口已经初始化的结果目录')
    write_text(config_file,js(config))
    with closing(sqlite3.connect(out/'members.sqlite')) as db:
        db.execute('CREATE TABLE IF NOT EXISTS members(path TEXT PRIMARY KEY,payload BLOB NOT NULL)')
        records, issues = read_checkpoints(db,out/'report',expected)
        resumed, imported = len(records), 0
        raw_count = sum(map(len,records.values()))
        failed = set()
        start = time.monotonic()
        summary = {}
        def status(state, phase):
            nonlocal summary
            summary = dict(status=state,phase=phase,run='bf16',members=len(records),
                           expected_members=len(expected),missing_members=len(expected)-len(records),
                           failed_members=len(failed),raw_records=raw_count,workers=workers,
                           resumed_members=resumed,imported_members=imported,
                           elapsed_s=round(time.monotonic()-start,1))
            write_text(out/'summary.json',js(summary))
        importing = False
        def accept(path, rows, notes):
            nonlocal raw_count,imported
            if path not in expected or path in records:
                raise ValueError(f'成员重复或不在采集契约中：{path}')
            bad = any(not str(i.get('reason','')).startswith('Capture marked skipped:') for i in notes)
            if bad or (not rows and not notes):
                failed.add(path)
            else:
                save_checkpoint(db,out/'report',path,rows,notes)
            records[path],issues[path] = rows, notes
            raw_count += len(rows)
            if importing:
                imported += 1
            if len(records)%10==0 or len(records)==1 or len(records)==len(expected) or path in failed:
                stage = '复用旧结果' if importing else '统计 BF16'
                print(f'{stage} {len(records)}/{len(expected)} 个成员，{raw_count} 条原值记录，'
                      f'{len(failed)} 个成员有问题',flush=True)
                status('running',stage)
        status('running','读取检查点')
        print(f'BF16 目标 {len(expected)} 个成员，已从本任务续跑 {resumed} 个；最多 {workers} 个进程。',flush=True)
        try:
            pending = expected-records.keys()
            if pending and args.reuse_online:
                importing = True
                reuse_online(args.reuse_online,root,pending,out,accept)
                importing = False
            pending = expected-records.keys()
            status('running','读取 BF16 分卷' if pending else '合并报告')
            if pending:
                scan_bf16(source,pending,out,work,CONFIG,workers,signature,accept)
            status('running','合并报告')
            observed = {r['id']:r for r in report_records('FINAL_REPORT.json',release)}
            accuracy = root/'accuracy_result.json'
            if accuracy.is_file():
                for row in report_records(accuracy.name,json.loads(accuracy.read_text(encoding='utf-8-sig'))):
                    observed.setdefault(row['id'],row)
            state = 'success' if len(records)==len(expected) and not failed and raw_count else 'partial'
            final = publish_report(out,records,issues,expected,
                                   {**summary,'phase':'完成','status':state},observed.values())
            final['elapsed_s'] = round(time.monotonic()-start,1)
            write_text(out/'summary.json',js(final))
            print(f"{final['status']}  {len(records)}/{len(expected)} 个成员，{out/'report'/'index.html'}",flush=True)
            return 0 if final['status']=='success' else 3
        except (Exception,KeyboardInterrupt) as exc:
            status('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed','作业中止')
            write_text(out/'summary.json',js({**summary,'reason':f'{type(exc).__name__}: {exc}'}))
            raise


def main(argv=None):
    here = Path(__file__).resolve().parent
    pkg = next((p for p in (here,here/'DeepSeek_Online_Stats',BASE/'DeepSeek_Online_Stats')
                if (p/'deepseek_numeric'/'ram_work.py').is_file()), BASE/'DeepSeek_Online_Stats')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=CAPTURE)
    p.add_argument('--toolkit',type=Path,default=pkg)
    p.add_argument('--out',type=Path,default=BASE/'deepseek_bf16_results')
    p.add_argument('--work-dir',type=Path,default=Path('/dev/shm'))
    p.add_argument('--workers',type=int,help='独立统计 BF16 文件的 CPU 进程数，默认按可用资源选择')
    p.add_argument('--reuse-online',type=Path,help='核验并复用旧版完整层的 BF16 原值，默认只使用本任务的检查点')
    args = p.parse_args(argv)
    for attr in ('root','toolkit','out','work_dir'):
        setattr(args,attr,getattr(args,attr).expanduser().resolve())
    if not (args.toolkit/'deepseek_numeric'/'ram_work.py').is_file():
        p.error('--toolkit 需要指向已解压的 DeepSeek_Online_Stats')
    if args.root==args.out or args.root in args.out.parents or args.out in args.root.parents:
        p.error('--out 与输入目录须独立')
    if args.work_dir==args.root or args.root in args.work_dir.parents:
        p.error('--work-dir 需要在输入目录外')
    if args.workers is not None and args.workers < 1:
        p.error('--workers 必须为正数')
    sys.path.insert(0,str(args.toolkit))
    from deepseek_numeric.ram_work import apply_thread_limits,plan_ram_work
    plan = plan_ram_work(args.work_dir)
    workers = args.workers or max(1,min(16,plan.cpu_count,plan.available_ram_bytes//(3*GIB),
                                       plan.available_tmpfs_bytes//GIB))
    apply_thread_limits(1)
    release,expected = open_contract(args.root)
    workers = min(workers,len(expected))
    args.out.mkdir(parents=True,exist_ok=True)
    print(f'本次只统计 BF16 原始操作数。CPU 配额 {plan.cpu_count}，内存可用 {plan.available_ram_bytes/GIB:.1f} GiB，'
          f'tmpfs 可用 {plan.available_tmpfs_bytes/GIB:.1f} GiB。',flush=True)
    with (args.out/'.bf16-only.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('同一 --out 已有 BF16-only 任务运行')
        with tempfile.TemporaryDirectory(prefix='deepseek-bf16-',dir=plan.work_dir) as folder:
            return run(args,Path(folder),workers,release,expected)
def _bf16_raw_member(path, filename, out, config, signature):
    """Compute the same native views, reductions and chart payloads as the original raw report."""
    from collections import Counter
    from pathlib import Path
    from deepseek_numeric.capture_index import path_identity
    from deepseek_numeric.pipeline import Results, digest, source_array
    from deepseek_numeric.rawstats import raw_stats
    from deepseek_numeric.reader import iter_tensors

    expected = path_identity(path)
    if not expected or expected['run'] != 'bf16':
        raise ValueError(f'需要 BF16 核心成员：{path}')
    store = Results(Path(out), signature, cache_records=False)
    rows, issues = [], []
    keys = Counter()
    try:
        with Path(filename).open('rb') as src:
            for meta, tensor in iter_tensors(path, src, issues=issues):
                if meta.get('schema_version') != 2 or any(meta.get(k) != v for k,v in expected.items()):
                    raise ValueError('成员内的张量身份或 schema 版本与 BF16 采集路径不一致')
                fmt = meta.pop('_format_stats', None)
                key = digest(signature, path, meta['key'], meta.get('representation'))
                keys[key] += 1
                if keys[key] > 1:
                    key = digest(key, keys[key])
                stats = raw_stats(tensor, **config)
                if fmt:
                    for field in ('metrics', 'charts'):
                        stats[field].update(fmt[field])
                meta.update(kind='raw', path=path, spool_itemsize=source_array(tensor)[0].itemsize)
                rows.append(store.add(key, meta, stats))
    except (OSError, MemoryError, ImportError):
        # System failures must not produce a successful or persistently skipped checkpoint.
        raise
    except Exception as exc:
        issues.append(dict(path=path, reason=f'{type(exc).__name__}: {exc}'))
        for row in rows:
            row['member_status'] = 'partial'
    if not rows and not issues:
        issues.append(dict(path=path, reason='No operand returned from selected core member'))
    return rows, issues


def scan_bf16(source, pending, out, work, config, workers, signature, on_result):
    """Read one BF16 stream and keep at most one tmpfs member per in-flight worker."""
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from contextlib import ExitStack, closing
    from multiprocessing import get_context
    from pathlib import Path
    import os
    from deepseek_numeric.archives import stream_groups
    from deepseek_numeric.capture_index import selected_groups
    from deepseek_numeric.ram_work import check_write_space, plan_ram_work

    if workers < 1:
        raise ValueError('workers 必须为正整数')
    if not pending:
        return set()
    work = Path(work)
    resources = plan_ram_work(work)
    # Bound the staged byte count independently of worker count. A single larger
    # member may proceed alone if it genuinely fits the measured free capacity.
    byte_budget = min(resources.available_ram_bytes // 2, resources.available_tmpfs_bytes * 3 // 4)
    groups = stream_groups(source, work_dir=work, path_filter=pending.__contains__)
    groups = selected_groups(groups, pending)
    seen = set()
    active = {}
    staged_bytes = 0

    def finish(block):
        nonlocal staged_bytes
        if not active:
            return
        done, _ = wait(active, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in done:
            path, filename, size = active.pop(future)
            try:
                rows, issues = future.result()
            finally:
                filename.unlink(missing_ok=True)
                staged_bytes -= size
            on_result(path, rows, issues)

    with ExitStack() as stack:
        pool = (stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
                if workers > 1 else None)
        for group in groups:
            with closing(iter(group)) as members:
                for member in members:
                    path, size = member.name, member.size
                    if path in seen:
                        raise ValueError(f'归档核心成员重复：{path}')
                    seen.add(path)
                    if len(seen) == 1:
                        print(f'已找到首个待统计 BF16 成员 {path}', flush=True)
                    finish(False)
                    while active and (len(active) >= workers or staged_bytes + size > byte_budget):
                        finish(True)
                    while True:
                        try:
                            check_write_space(work, size)
                            break
                        except OSError:
                            if not active:
                                raise
                            finish(True)
                    with member.open() as src:
                        if pool is None:
                            rows, issues = _bf16_raw_member(path, src.name, out, config, signature)
                            on_result(path, rows, issues)
                        else:
                            # The TAR iterator unlinks its own copy on advance.
                            # A tmpfs hard link keeps mmap-friendly storage live for this task.
                            filename = work / f'bf16-member-{len(seen)}.pt'
                            os.link(src.name, filename)
                            try:
                                future = pool.submit(_bf16_raw_member, path, filename, out, config, signature)
                            except BaseException:
                                filename.unlink(missing_ok=True)
                                raise
                            active[future] = (path, filename, size)
                            staged_bytes += size
        while active:
            finish(True)
    return seen
def _read_legacy_bf_layer(folder, signature, layer, expected):
    """Validate the published online layer before selecting its BF16 source records."""
    import csv
    import gzip
    import json
    import math
    from collections import Counter, defaultdict
    from deepseek_numeric.capture_index import path_identity
    from deepseek_numeric.pipeline import digest
    from deepseek_numeric.simulation import load_charts

    report = folder / 'report'
    receipt = json.loads((folder/'finished.json').read_text(encoding='utf8'))
    summary = json.loads((report/'summary.json').read_text(encoding='utf8'))
    if (receipt.get('signature') != signature or summary.get('source_signature') != signature or
            summary.get('status') != 'success' or summary.get('index_mode') != 'staged_contract' or
            not summary.get('lean_report') or summary.get('failed_members') != 0 or
            summary.get('missing_contract_members') != 0 or
            summary.get('members') != 2*len(expected) or summary.get('candidate_members') != 2*len(expected)):
        raise ValueError('旧层签名、覆盖或状态不符')
    version = digest('analysis-v2-schema2.3',digest('full-layer-v1',signature,layer),[],
                     dict(chunk_size=262144,sample_size=131072,seed=42))
    by_path, issues = defaultdict(list), defaultdict(list)
    kinds, keys = Counter(), set()
    with (report/'records.jsonl').open(encoding='utf8') as src:
        for line in src:
            row = json.loads(line)
            kinds[row['kind']] += 1
            if row['kind'] != 'raw' or row.get('run') != 'bf16':
                continue
            path = row['path']
            meta = path_identity(path)
            if path not in expected or meta is None or any(row.get(k) != v for k,v in meta.items()):
                raise ValueError('旧原值记录的位置与发布契约不符')
            key = digest(version,'raw',path,digest(signature,path),row['key'],row.get('representation'))
            if (key != row['id'] or key in keys or row.get('member_status') == 'partial' or
                    math.prod(row['shape']) != row['metrics']['numel'] or
                    row.get('chart_js') != f'charts/{key}.js' or 'signed_hist' not in row.get('chart_keys',[]) or
                    set(load_charts(report,row)) != set(row['chart_keys'])):
                raise ValueError('旧原值记录的来源、元素数或图表校验失败')
            keys.add(key)
            by_path[path].append(row)
    if (set(by_path) != expected or dict(kinds) != summary.get('kinds') or
            sum(kinds.values()) != receipt.get('rows')):
        raise ValueError('旧层的成员或统计记录数量不全')
    with gzip.open(report/'issues.csv.gz','rt',encoding='utf-8-sig',newline='') as src:
        for issue in csv.DictReader(src):
            if issue.get('path') in expected and issue['reason'].startswith('Capture marked skipped:'):
                issues[issue['path']].append(issue)
    return by_path, issues


def _legacy_chart(src, dst):
    """Publish in place via a hard link on one filesystem, else atomic copy."""
    import errno
    import os
    import shutil
    import tempfile
    from pathlib import Path
    try:
        os.link(src,dst)
        return
    except FileExistsError:
        if os.path.samefile(src,dst):
            return
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
            raise
    with tempfile.TemporaryDirectory(prefix='import-',dir=dst.parent) as folder:
        tmp = Path(folder)/dst.name
        shutil.copyfile(src,tmp)
        os.replace(tmp,dst)


def reuse_online(old, root, pending, out, on_result):
    """Optionally import completed legacy layers while holding their parent job's lock."""
    import fcntl
    import json
    import zlib
    from pathlib import Path
    from deepseek_numeric.archives import source_signature
    from deepseek_numeric.capture_index import CORE_FILES, release_report
    from deepseek_numeric.pipeline import digest

    if not old:
        return set()
    old, root, out = (Path(p).resolve() for p in (old,root,out))
    layers = old/'operands'/'layers'
    if not layers.is_dir() or not any(layers.glob('layer_*/finished.json')):
        return set()
    completed = set()
    try:
        lock = (old/'.full_analysis.lock').open('rb')
    except OSError as exc:
        print(f'未复用旧任务：{exc}',flush=True)
        return completed
    with lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
            cfg = json.loads((old/'configuration.json').read_text(encoding='utf8'))
            if cfg['capture'] != str(root) or cfg.get('stats_only') is not True or cfg.get('keep_operand_sums') is not False:
                raise ValueError('旧任务使用了不同的采集目录或计算模式')
            # These values are derived from the distributed ZIP. The same metric
            # implementation must also be used by this job for its other members.
            from bulk_dw import package_hash
            code_hash = 'b01164b57194edf2cb5fdb6216ffe589a5a6e3c14973a13ffad26965616c2fa9'
            launcher_hash = '7edaae7a3b8652b89acdbdff9c21967107c44267f457ac0475a264205aabe460'
            if package_hash() != code_hash:
                raise ValueError('当前统计实现与旧版不同')
            # Older jobs persisted only a joint identity: this metadata check may
            # resolve both sets of LFS pointers, but does not decompress any MXFP8 data.
            fp = source_signature(root)
            if cfg['source_signature'] != fp:
                raise ValueError('旧任务发布后分卷或采集来源有变化')
            signature = digest('online-stats-v1',digest('complete-capture-v1',fp,code_hash,launcher_hash,
                                                      False,cfg['temporal_positions']))
            contract = release_report(root)['contract']
        except (OSError,ValueError,TypeError,KeyError,ImportError) as exc:
            print(f'未复用旧任务（{exc}），继续读取 BF16。',flush=True)
            return completed
        (out/'report'/'charts').mkdir(parents=True,exist_ok=True)
        requested = set(pending)
        for layer in contract['layers']:
            folder = layers / f'layer_{layer:02d}'
            if not (folder/'finished.json').is_file():
                continue
            expected = {f'bf16.tar.zst/bf16/module_dump/step_{s:04d}/rank_{r}/layer_{layer:02d}/{c}/{f}'
                        for s in contract['collected_steps'] for r in range(contract['ranks'])
                        for c in contract['modules'] for f in CORE_FILES}
            wanted = expected & requested
            if not wanted:
                continue
            try:
                rows,issues = _read_legacy_bf_layer(folder,signature,layer,expected)
            except (OSError,EOFError,ValueError,TypeError,KeyError,zlib.error) as exc:
                print(f'第 {layer} 层未复用（{exc}），将从 BF16 重算。',flush=True)
                continue
            for path in sorted(wanted):
                for row in rows[path]:
                    chart = row['chart_js']
                    _legacy_chart(folder/'report'/chart,out/'report'/chart)
                on_result(path,rows[path],issues[path])
                completed.add(path)
            print(f'第 {layer} 层复用旧任务的 {len(wanted)} 个 BF16 成员。',flush=True)
    return completed
def publish_report(out, records_by_path, issues_by_path, expected, summary, optional_observed=()):
    """Publish a BF16 dashboard and its CSV/JSON inputs without a second row list."""
    import csv
    import math
    from collections import Counter, defaultdict
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from deepseek_numeric.dashboard import render_dashboard
    from deepseek_numeric.pipeline import DIMS, csv_table, digest, js, write_text

    report = Path(out) / 'report'
    report.mkdir(parents=True, exist_ok=True)
    expected = set(expected)
    missing = sorted(expected.difference(records_by_path))
    coverage_dims = ('run','step','role','phase','consumer_role','component','dtype','representation')
    coverage = defaultdict(lambda: [0, 0])
    metas = dict.fromkeys(('kind','run',*DIMS,'name','dtype','shape'))
    kinds = Counter()
    ids = set()

    def flattened(row):
        header = {k:v for k,v in row.items() if k not in ('metrics','chart_js','charts','chart_keys')}
        return {**header, **row['metrics']}

    def rows():
        for path in sorted(expected.intersection(records_by_path)):
            for row in records_by_path[path]:
                if row.get('run') != 'bf16' or row.get('kind') != 'raw' or row.get('path') != path:
                    raise ValueError(f'记录与 BF16 来源不符：{path}')
                yield row
        for row in optional_observed:
            if row.get('kind') == 'observed' and row.get('run') == 'bf16':
                yield row

    issues = [issue for path in sorted(issues_by_path) for issue in issues_by_path[path]]
    issues.extend({'path':p,'reason':'未读到发布清单中的 BF16 核心文件'}
                  for p in missing if not issues_by_path.get(p))
    with TemporaryDirectory(prefix='.bf16-report-', dir=report) as temp:
        temp = Path(temp)
        with (temp/'records.jsonl').open('w', encoding='utf-8') as dst:
            for row in rows():
                ident = row['id']
                if ident in ids:
                    raise ValueError(f'重复 BF16 报告记录 {ident}')
                ids.add(ident)
                # Keep charts in a sidecar so offline filtering and simulate can fetch
                # individual distributions without reading every histogram into memory.
                if row.get('charts') and not row.get('chart_js'):
                    rel = Path('charts') / (digest(ident)+'.js')
                    charts = row['charts']
                    write_text(report/rel, 'window.DSN_CHARTS['+js(ident)+']='+js(charts)+';')
                    row = {**row, 'chart_js':rel.as_posix(), 'chart_keys':list(charts)}
                if 'charts' in row:
                    row = {k:v for k,v in row.items() if k != 'charts'}
                if row.get('chart_js') and not (report/row['chart_js']).is_file():
                    raise FileNotFoundError(report/row['chart_js'])
                dst.write(js(row)+'\n')
                metas.update(dict.fromkeys(flattened(row)))
                kinds[row['kind']] += 1
                if row['kind'] == 'raw':
                    total = coverage[tuple(row.get(k) for k in coverage_dims)]
                    total[0] += 1
                    total[1] += math.prod(row['shape'])

        import json
        with (temp/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(metas))
            writer.writeheader()
            def dashboard_rows():
                with (temp/'records.jsonl').open(encoding='utf-8') as records:
                    for line in records:
                        row = json.loads(line)
                        writer.writerow({k:js(v) if isinstance(v,(list,tuple,dict)) else v
                                         for k,v in flattened(row).items()})
                        yield row
            render_dashboard(temp, dashboard_rows())

        table = [{**dict(zip(coverage_dims,key)), 'tensors':n, 'elements':elements}
                 for key,(n,elements) in coverage.items()]
        csv_table(temp/'coverage.csv', table, (*coverage_dims, 'tensors','elements'))
        csv_table(temp/'issues.csv', issues, ('path','key','reason'))
        final = dict(summary, kinds=dict(kinds), issues=len(issues))
        if missing and final['status']=='success':
            final['status'] = 'partial'
        write_text(temp/'summary.json', js(final))
        for name in ('records.jsonl','metrics.csv','coverage.csv','issues.csv','index.html','summary.json'):
            (temp/name).replace(report/name)
    return final


if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError,ValueError,KeyError,ImportError,RuntimeError,sqlite3.Error) as exc:
        sys.exit(f'BF16 统计未完成：{exc}')
