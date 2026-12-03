"""Stream the capture archives, index provenance, and compare compatible tensor leaves."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from contextlib import ExitStack, closing
import csv
import fnmatch
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np

from .archives import stream_groups, source_signature
from .capture_index import contract_entries, path_identity, release_report, selected_groups
from .dashboard import render_dashboard
from .pairmetrics import pair_stats
from .rawstats import raw_stats
from .replay import replay_pairs
from .reader import infer_meta, iter_tensors, supported_path
from .temporal import ROUTE_EVIDENCE, SAMPLE_EVIDENCE, TOKEN_EVIDENCE, temporal_coordinate_key, temporal_stats
from .runmetrics import is_report_name, report_records


def js(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(*value):
    return hashlib.sha256(js(value).encode()).hexdigest()[:32]


def write_text(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(data, encoding='utf-8')
    os.replace(tmp, path)


def csv_table(path, rows, first=()):
    fields = list(dict.fromkeys([*first, *(k for row in rows for k in row)]))
    tmp = path.with_suffix(path.suffix+'.partial')
    dest = (gzip.open(tmp,'wt',encoding='utf-8-sig',newline='',compresslevel=3)
            if path.suffix == '.gz' else tmp.open('w',encoding='utf-8-sig',newline=''))
    with dest as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: js(v) if isinstance(v, (dict, list, tuple)) else v for k,v in row.items()})
    tmp.replace(path)


def json_lines(path, records):
    tmp = path.with_suffix('.jsonl.partial')
    with tmp.open('w', encoding='utf-8') as f:
        for record in records:
            f.write(js(record))
            f.write('\n')
    tmp.replace(path)


def signatures(root):
    return digest('capture-index-schema2-2',str(root),source_signature(root))


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def inventory(root, out, work, fresh=False, *, use_contract=False):
    index_path = out / 'inventory.json'
    stamp = signatures(root)
    release = release_report(root)
    if use_contract and not fresh:
        direct=contract_entries(root,release,stamp)
        if direct is not None:
            log(f'按已验证读取器和采集契约选择候选文件，将在读流时核对实际路径。归档中声明了 {len(direct["entries"])} 个核心文件。')
            return direct
    if index_path.exists() and not fresh:
        saved = json.loads(index_path.read_text(encoding='utf-8'))
        if saved['signature'] == stamp:
            return saved
    log('建立归档清单，顺序扫描压缩分卷并读取小型 JSON 元数据。')
    entries, docs, notes = [], {}, []
    names = set()
    for group in stream_groups(root, work_dir=work, headers_only=True):
        log(f'清点 {group.name}')
        for m in group:
            if m.name in names:
                raise ValueError(f'归档成员重名，无法唯一定位 {m.name}')
            names.add(m.name)
            entries.append(dict(path=m.name, bytes=m.size, fingerprint=m.fingerprint))
            if m.name.lower().endswith('.jsonl') and is_report_name(m.name):
                with m.open() as f:
                    for line_no, line in enumerate(f,1):
                        if line.strip():
                            try:
                                doc=json.loads(line)
                                # Persist only recognized metrics, avoiding large per-example predictions.
                                for rec in report_records(m.name+'#L'+str(line_no),doc):
                                    docs['@observed/'+rec['id']]=rec
                            except (UnicodeError,ValueError) as err:
                                notes.append(dict(path=m.name,key=line_no,reason=f'JSONL: {err}'))
            if (m.name.lower().endswith('.json') and m.size <= 12*1024**2
                    and (release is None or is_report_name(m.name))):
                try:
                    with m.open() as f:
                        docs[m.name] = json.loads(f.read().decode('utf-8-sig'))
                except (UnicodeError, ValueError) as e:
                    notes.append(dict(path=m.name, reason=f'JSON: {e}'))
    index = dict(signature=stamp, entries=entries, documents=docs, issues=notes, mode="inventory", release_schema2=release is not None)
    write_text(index_path, js(index))
    csv_table(out/'members.csv', [
        dict(path=e['path'], bytes=e['bytes'], **(path_identity(e['path']) or infer_meta(e['path']))) for e in entries
    ], ('path','run','step','rank','layer','component','role','bytes'))
    return index


def sidecar(path, docs):
    p = PurePosixPath(path)
    names = (p.parent/'metadata.json', p.parent/'meta.json', p.with_suffix('.json'),
             p.with_name(p.stem+'.meta.json'))
    info = {}
    for name in names:
        value = docs.get(str(name))
        if isinstance(value,dict):
            info.update(value)
    return info


def values(s):
    return [p.strip() for p in (s or '').split(',') if p.strip()]


def permitted(meta, opts):
    for field, patterns in opts.items():
        if patterns and not any(fnmatch.fnmatchcase(str(meta.get(field)), p) for p in patterns):
            return False
    return True


def canonical_parent(path):
    parent = str(PurePosixPath(path.replace('::','/')).parent)
    # Both runs may place their branch name in the split TAR filename or in a directory.
    parts = parent.split('/')
    marker = re.compile(r'(?<![a-z0-9])(bf16|bfloat16|mxfp8)(?![a-z0-9])', re.I)
    out = []
    for segment in parts:
        if re.fullmatch(r'(?:bf16|bfloat16|mxfp8)(?:\.tar(?:\.\w+)?|\.zip)?',segment,re.I):
            continue
        segment = marker.sub('FORMAT', segment)
        segment = re.sub(r'(?i)((?:global[_-]?)?step|rank|layer|microbatch|expert)([_-]*)\d+', r'\1\2N', segment)
        out.append(segment)
    return '/'.join(out)


DIMS = ('step','rank','layer','component','role','expert','microbatch')


def logical(meta):
    explicit = meta.get('pair_id')
    if explicit is None:
        label = ('source',canonical_parent(meta['path']),meta['name'])
    elif isinstance(explicit,(str,int)) and not isinstance(explicit,bool) and str(explicit).strip():
        label = ('manifest',explicit)
    else:
        raise ValueError('pair_id must be a nonempty string or integer')
    return tuple(meta.get(d) for d in DIMS) + (js(label),)


def alignment(ref, est, args):
    a, b = ref.get('identity_evidence',{}), est.get('identity_evidence',{})
    fields = a.keys() & b.keys()
    if any(a[k] != b[k] for k in fields):
        return False,'记录的样本、token 或路由标识冲突'
    if ref['shape'] != est['shape']:
        return False,'shape 不一致'
    if ref['role'] in ('W','dW'):
        if ref.get('parameter_layout') != est.get('parameter_layout'):
            return False,'记录的参数分片布局或全局坐标不一致'
        return True,'相同参数与分片坐标'
    expert = ref.get('expert') is not None or 'expert' in str(ref.get('component','')).lower()
    has_tokens = bool(fields & TOKEN_EVIDENCE)
    has_inputs = has_tokens or bool(fields & SAMPLE_EVIDENCE)
    has_route = bool(fields & ROUTE_EVIDENCE)
    if ref['role']=='logits' and not has_tokens and not args.aligned_rows:
        return False,'logits 缺少相同输入 token 序列的证据'
    if has_inputs and (not expert or has_route):
        label = '输入 token 序列一致' if has_tokens else '样本标识一致'
        return True,label + ('，路由标识一致' if expert else '')
    if args.aligned_rows:
        return True,'操作者已确认样本顺序与路由坐标'
    if expert or args.require_ids:
        return False,'缺少可验证的样本或路由对齐信息'
    return True,'仅张量坐标一致，样本顺序未验证'


def source_array(t):
    if isinstance(t,np.ndarray):
        return t,'numpy'
    if str(t.dtype)=='torch.bfloat16':
        import torch
        return t.detach().view(torch.int16).numpy(),'bf16_bits'
    return t.detach().numpy(),'numpy'


class Spool:
    def __init__(self,directory,budget):
        self.dir=Path(directory)
        self.budget=budget
        self.used=0

    def put(self,key,tensor):
        arr,encoding=source_array(tensor)
        required=arr.nbytes+256
        if self.used+required>self.budget or shutil.disk_usage(self.dir).free<required+2**20:
            raise OSError(f'缓存需要更多空间（已用 {self.used/2**30:.2f} GiB），'
                          '请使用 --ranks / --layers / --steps 缩小范围，或调整 --cache-gib / --work-dir。')
        path=self.dir/(key+'.npy')
        np.save(path,arr,allow_pickle=False)
        size=path.stat().st_size
        self.used+=size
        return (path,encoding,size)

    @staticmethod
    def get(item):
        arr=np.load(item[0],mmap_mode='c',allow_pickle=False)
        if item[1]=='bf16_bits':
            import torch
            return torch.from_numpy(arr).view(torch.bfloat16)
        return arr

    def drop(self,item):
        if item and item[0].exists():
            item[0].unlink()
            self.used-=item[2]


def interleaved(groups):
    # Drain compressed BF16 and MXFP8 streams at approximately the same pace.
    # Loose file groups are chained per branch so the number of open file handles is bounded.
    buckets=defaultdict(list)
    for group in groups:
        buckets[infer_meta(group.name)['run']].append(group)
    def chain(groups):
        for group in groups:
            iterator=iter(group)
            try:
                yield from iterator
            finally:
                if hasattr(iterator,'close'):
                    iterator.close()
    with ExitStack() as stack:
        active=deque(stack.enter_context(closing(chain(b))) for b in buckets.values())
        while active:
            it=active.popleft()
            obj=next(it,None)
            if obj is not None:
                yield obj
                active.append(it)


class Results:
    def __init__(self,out,settings,*,cache_records=True):
        self.out=out
        self.report=out/'report'
        self.report.mkdir(parents=True,exist_ok=True)
        self.cache=out/'.state'/settings if cache_records else None
        if self.cache is not None:
            self.cache.mkdir(parents=True,exist_ok=True)

    def cached(self,key):
        if self.cache is None:
            return None
        f=self.cache/(key+'.json')
        if f.exists():
            obj=json.loads(f.read_text(encoding='utf8'))
            if not obj.get('chart_js') or (self.report/obj['chart_js']).exists():
                return obj

    def add(self,key,meta,result):
        charts=result.get('charts',{})
        rec={**meta,'id':key,'metrics':result['metrics'],'chart_keys':list(charts)}
        if charts:
            rel=f'charts/{key}.js'
            write_text(self.report/rel,'window.DSN_CHARTS['+js(key)+']='+js(charts)+';')
            rec['chart_js']=rel
        if self.cache is not None:
            write_text(self.cache/(key+'.json'),js(rec))
        return rec


def parameters(args):
    return dict(chunk_size=args.chunk_size,sample_size=args.sample_size,seed=args.seed)


def process(args,idx,root,out,work,rules):
    docs=idx['documents']
    filt={f:values(getattr(args,k,None)) for f,k in [('step','steps'),('rank','ranks'),('layer','layers'),
              ('component','components'),('role','roles'),('expert','experts'),('microbatch','microbatches'),
              ('run','runs'),('phase','phases'),('consumer_role','consumer_roles')]}
    version=digest('analysis-v2-schema2.3',idx['signature'],rules,parameters(args))
    lean=getattr(args,'lean_report',False)
    store=Results(out,version,cache_records=not lean)
    records, issues, lookup = {},list(idx['issues']),defaultdict(lambda:defaultdict(list))
    candidates, fingerprints = set(),{}
    for e in idx['entries']:
        p=e['path']
        if not supported_path(p) or not fnmatch.fnmatchcase(p,args.path_glob):
            continue
        core=path_identity(p)
        if idx.get('release_schema2') and core is None:
            continue
        m=core or infer_meta(p,metadata=sidecar(p,docs))
        # Nested roles, experts, and components may only be present in TensorDict keys.
        overridden=any(fnmatch.fnmatchcase(p,r.get('path','*')) for r in rules)
        if not overridden and not permitted(m,{k:v for k,v in filt.items() if (k in ('run','step','rank','layer','microbatch') or (core and k in ('role','component'))) and m.get(k) not in (None,'unknown')}):
            continue
        candidates.add(p)
        fingerprints[p]=e['fingerprint']
    raw_only=args.raw_only or (len(filt['run'])==1 and filt['run'][0] in ('bf16','mxfp8'))
    log(f'候选成员 {len(candidates)}；开始读取张量。')
    for p,doc in docs.items():
        for rec in ([doc] if p.startswith('@observed/') else report_records(p,doc)):
            if permitted(rec,{k:v for k,v in filt.items() if k in ('step','run')}) and not any(filt[k] for k in ('role','rank','component','layer','expert','microbatch','phase','consumer_role')):
                records[rec['id']]=rec
    audit, pending, paired, tparts = {},{}, {},{}
    temporal_keys, temporal_audit = {},{}
    position_policy = getattr(args,'temporal_positions','verified')
    counts=Counter()
    local_id_counts=Counter()
    excluded_keys=set()
    with tempfile.TemporaryDirectory(prefix='numeric-pairs-',dir=work) as tmp:
        spool=Spool(tmp,int(args.cache_gib*2**30))
        temporal_dir=Path(tmp)/'temporal'
        temporal_dir.mkdir()
        dcache=Spool(temporal_dir,int(args.temporal_cache_gib*2**30))
        deferred={}
        groups=stream_groups(root,work_dir=work,path_filter=candidates.__contains__)
        groups=selected_groups(groups,candidates)
        def save_pair(k,rr,yy,ref,val):
            reason=audit[k]
            key=digest(version,'pair',rr['id'],yy['id'],reason)
            pr=store.cached(key)
            if pr is None:
                pr=store.add(key,{**{d:rr.get(d) for d in (*DIMS,'name','key','pair_id')},
                    'kind':'pair','run':'paired','dtype':rr['dtype']+'/'+yy['dtype'],'shape':rr['shape'],
                    'phase':rr.get('phase'),'consumer_role':yy.get('consumer_role') or rr.get('consumer_role'),
                    'ref_consumer_role':rr.get('consumer_role'),'estimate_consumer_role':yy.get('consumer_role'),
                    'ref_consumer_op':rr.get('consumer_op'),'estimate_consumer_op':yy.get('consumer_op'),
                    'ref_record_index':rr.get('record_index'),'estimate_record_index':yy.get('record_index'),
                    'ref_call_id':rr.get('call_id'),'estimate_call_id':yy.get('call_id'),
                    'path':rr['path'],'estimate_path':yy['path'],'ref_id':rr['id'],'estimate_id':yy['id'],
                    'alignment':reason},pair_stats(ref,val,logits=rr['role']=='logits',**parameters(args)))
            records[key]=pr
            paired[k]=key
            if args.temporal:
                coord,basis = temporal_coordinate_key(rr,yy,position_policy)
                temporal_audit[k] = basis if rr.get('step') is not None else '缺少采样步编号'
                if coord is not None and rr.get('step') is not None:
                    temporal_keys[k] = (*k[1:], coord)
                    needed = sum(source_array(t)[0].nbytes+256 for t in (ref,val))
                    if needed <= dcache.budget-dcache.used and needed+2**20 < shutil.disk_usage(dcache.dir).free:
                        tparts[k]=(dcache.put(rr['id'],ref),dcache.put(yy['id'],val))

        def invalidate(k, reason):
            excluded_keys.add(k)
            deferred.pop(k,None)
            audit[k]=reason
            spool.drop(pending.pop(k,None))
            if k in paired:
                records.pop(paired.pop(k),None)
            temporal_keys.pop(k,None)
            temporal_audit.pop(k,None)
            for item in tparts.pop(k,()):
                dcache.drop(item)

        def register(meta,t,member_keys,member_rows):
            fmt=meta.pop('_format_stats',None)
            p=meta['path']
            k=None
            if not raw_only and meta['run'] in ('bf16','mxfp8'):
                k=logical(meta)
                member_keys.add(k)
            source_key=digest(version,'raw',p,fingerprints[p],meta['key'],meta.get('representation'))
            local_id_counts[source_key]+=1
            if local_id_counts[source_key]>1:
                source_key=digest(source_key,local_id_counts[source_key])
            raw=store.cached(source_key)
            if raw is None:
                stats=raw_stats(t,**parameters(args))
                if fmt:
                    for section in ('metrics','charts'):
                        stats[section].update(fmt[section])
                raw=store.add(source_key,dict(meta,kind='raw',spool_itemsize=source_array(t)[0].itemsize),stats)
            records[source_key]=raw
            counts['tensor']+=1
            member_rows.append(source_key)
            if k is None:
                return
            row=lookup[k]
            row[meta['run']].append(source_key)
            if k in excluded_keys:
                return
            if len(row[meta['run']])>1:
                invalidate(k,'同一标识重复，已排除所有该标识的配对')
                return
            if len(row)==1:
                arr,_=source_array(t)
                if arr.nbytes+256 <= spool.budget-spool.used and arr.nbytes+2**20 < shutil.disk_usage(spool.dir).free:
                    pending[k]=spool.put(source_key,t)
                return
            rr=records[row['bf16'][0]]
            yy=records[row['mxfp8'][0]]
            good, reason=alignment(rr,yy,args)
            audit[k]=reason
            if not good:
                spool.drop(pending.pop(k,None))
                return
            if k not in pending:
                if not args.temporal:
                    key=digest(version,'pair',rr['id'],yy['id'],reason)
                    saved=store.cached(key)
                    if saved is not None:
                        records[key]=saved
                        paired[k]=key
                        return
                deferred[k]=(k,rr,yy)
                return
            first=pending[k]
            other=spool.get(first)
            ref,val=(other,t) if meta['run']=='mxfp8' else (t,other)
            save_pair(k,rr,yy,ref,val)
            del other,ref,val
            spool.drop(first)
            del pending[k]
        with closing(interleaved(groups)) as members:
            for m in members:
                p=m.name
                if p not in candidates:
                    continue
                counts['members']+=1
                if counts['members']==1:
                    log('已找到首个实际成员 '+p)
                metadata=sidecar(p,docs)
                file_issues=[]
                member_keys,member_rows=set(),[]
                member_failure=None
                try:
                    with m.open() as src:
                        leaves=iter_tensors(p,src,metadata=metadata,overrides=rules,issues=file_issues)
                        for meta,t in leaves:
                            if not permitted(meta,filt):
                                continue
                            meta['path']=p
                            register(meta,t,member_keys,member_rows)
                except (OSError, MemoryError, ModuleNotFoundError):
                    raise
                except Exception as err:
                    member_failure=f'{type(err).__name__}: {err}'
                if member_failure:
                    file_issues.append(dict(path=p,reason=member_failure))
                    for k in member_keys:
                        invalidate(k,'成员处理未完成，已撤销该成员参与的配对')
                    for ident in member_rows:
                        records[ident]={**records[ident],'member_status':'partial'}
                if member_failure or any(x['reason'].startswith(('Schema2 operand skipped:',
                        'No operand returned', 'No operand records')) for x in file_issues):
                    counts['failed_members']+=1
                if any(x['reason'].startswith('Capture marked skipped:') for x in file_issues):
                    counts['capture_declared_skip_members']+=1
                issues.extend(file_issues)
                if counts['members']%args.progress_every==0 or counts['members']==len(candidates):
                    log(f"{counts['members']}/{len(candidates)} 个成员，{counts['tensor']} 个张量，"
                        f"{len(paired)} 对，暂存 {spool.used/2**30:.2f} GiB")
                if counts['members']==len(candidates):
                    break
        if counts['members']!=len(candidates):
            raise ValueError(f'只找到 {counts["members"]}/{len(candidates)} 个目标成员。请检查采集目录，使用 --scan-inventory 从实际 TAR 头建立清单。')
        for value in pending.values():
            spool.drop(value)
        if deferred:
            log(f'缓存上限触发，分批回读 {len(deferred)} 个已确认匹配的张量对。')
            replay_pairs(root,list(deferred.values()),work_dir=work,budget=spool.budget,rules=rules,
                         metadata_for=lambda p:sidecar(p,docs),spool=spool,on_pair=save_pair)
        if args.temporal:
            def profile_sum(array):
                profile=raw_stats(array,**parameters(args))
                return dict(metrics=profile['metrics'],charts={'signed_hist':profile['charts']['signed_hist']})

            groups_t=defaultdict(list)
            for k,series in temporal_keys.items():
                groups_t[series].append(k)
            for k,basis in temporal_audit.items():
                if k not in temporal_keys:
                    pr=records[paired[k]]
                    issues.append(dict(path=pr['path'], key=pr['key'], reason=f'时间累计跳过：{basis}'))
            reread = len(temporal_keys)-len(tparts)
            if reread:
                log(f'时间累计输入缓存达到上限，另有 {reread} 对将按需回读；提高 --temporal-cache-gib 可减少分卷扫描。')
            expected=args.expected
            if expected is None:
                report_doc=docs.get('FINAL_REPORT.json',{})
                contract=report_doc.get('contract',{}) if isinstance(report_doc,dict) else {}
                schedule=contract.get('collected_steps') if isinstance(contract,dict) else None
                steps=schedule or {k[0] for k in lookup if k[0] is not None}
                expected=sorted(s for s in steps if permitted({'step':s},{'step':filt['step']}))
            for series, keys in groups_t.items():
                keys=sorted(keys,key=lambda k:k[0])
                series_id=digest(version,'temporal',position_policy,series,[paired[k] for k in keys])
                dest=out/'temporal_tensors'/series_id
                target=dest/'signed_sum.npy' if getattr(args,'retain_temporal_sums',True) else None
                mean_target=dest/'signed_mean.npy' if getattr(args,'save_temporal_mean',False) else None
                def observations():
                    for k in keys:
                        if k in tparts:
                            a,b=tparts[k]
                            yield k[0],dcache.get(a),dcache.get(b)
                        else:
                            sides=lookup[k]
                            task=(k,records[sides['bf16'][0]],records[sides['mxfp8'][0]])
                            recovered=[]
                            replay_pairs(root,[task],work_dir=work,budget=spool.budget,rules=rules,
                                         metadata_for=lambda p:sidecar(p,docs),spool=spool,
                                         on_pair=lambda key,rr,yy,ref,val:recovered.append((ref,val)))
                            yield (k[0],*recovered.pop())
                try:
                    result=temporal_stats(observations(),work_dir=work,chunk_size=args.chunk_size,
                            expected_steps=expected,save_latest=target,save_mean=mean_target,
                            profile_final=profile_sum if lean else None)
                    for k, rec in zip(keys,result):
                        base={d:v for d,v in records[paired[k]].items() if d not in ('metrics','chart_keys','chart_js')}
                        ident=digest(series_id,k[0])
                        temporal_row={**base,**rec,'kind':'temporal','id':ident,'run':'paired',
                           'temporal_series':series_id,'temporal_positions':position_policy,
                           'temporal_alignment':temporal_audit[k],'latest_step':keys[-1][0],
                           'latest_file':str(target.relative_to(out)) if target else None,
                           'mean_file':str(mean_target.relative_to(out)) if mean_target else None}
                        if rec.get('charts'):
                            del temporal_row['charts']
                            temporal_row=store.add(ident,temporal_row,rec)
                        records[ident]=temporal_row
                except (ValueError,ArithmeticError) as e:
                    issues.append(dict(path=records[paired[keys[0]]]['path'],reason=f'时间累计跳过 {e}'))
                    for k in keys:
                        temporal_audit[k]=str(e)
                        temporal_keys.pop(k,None)
                for k in keys:
                    for item in tparts.pop(k,()):
                        dcache.drop(item)
    pair_rows=[]
    for k,row in lookup.items():
        rids=row.get('bf16',[]); vids=row.get('mxfp8',[])
        pair_rows.append(dict(**dict(zip(DIMS,k)),name=records[(rids or vids)[0]]['name'],
            phase=records[(rids or vids)[0]].get('phase'),
            ref_consumer_roles=[records[i].get('consumer_role') for i in rids],
            estimate_consumer_roles=[records[i].get('consumer_role') for i in vids],
            status='paired' if k in paired else 'skipped',reason=audit.get(k,'缺少另一运行对应张量'),
            temporal_status=('included' if k in temporal_keys else 'skipped') if args.temporal else None,
            temporal_reason=temporal_audit.get(k,audit.get(k,'缺少另一运行对应张量')) if args.temporal else None,
            bf16_ids=rids,mxfp8_ids=vids,bf16_paths=[records[i]['path'] for i in rids],
            mxfp8_paths=[records[i]['path'] for i in vids]))
    report=store.report
    all_records=list(records.values())
    csv_table(report/('pairing.csv.gz' if lean else 'pairing.csv'),pair_rows,('status','reason',*DIMS,'name'))
    csv_table(report/('issues.csv.gz' if lean else 'issues.csv'),issues,('path','key','reason'))
    json_lines(report/'records.jsonl',all_records)
    if not lean:
        flat=[{**{k:v for k,v in r.items() if k not in ('metrics','chart_js','charts','chart_keys')},**r['metrics']} for r in all_records]
        csv_table(report/'metrics.csv',flat,('kind','run',*DIMS,'name','dtype','shape'))
        coverage=defaultdict(lambda:Counter(tensors=0,elements=0))
        for rec in all_records:
            if rec['kind']=='raw':
                slot=coverage[tuple(rec.get(d) for d in ('run','step','role','phase','consumer_role','component','dtype','representation'))]
                slot['tensors']+=1
                slot['elements']+=int(np.prod(rec['shape'],dtype=object))
        csv_table(report/'coverage.csv',[{**dict(zip(('run','step','role','phase','consumer_role','component','dtype','representation'),k)),**v}
                for k,v in coverage.items()],('run','step','role','phase','consumer_role','component','dtype','representation','tensors','elements'))
        render_dashboard(report,all_records)
    status='empty' if not counts['tensor'] else ('partial' if counts['failed_members'] else 'success')
    if idx.get('release_schema2') and not counts['tensor'] and filt['role']:
        log('本次核心捕获的角色是 W、A、dY。局部 dX、dW 可通过 replay_gemm.py 重算。')
    summary=dict(status=status,failed_members=counts['failed_members'],capture_declared_skip_members=counts['capture_declared_skip_members'],
                 index_mode=idx.get('mode','inventory'),members=counts['members'],candidate_members=len(candidates),kinds=dict(Counter(r['kind'] for r in all_records)),
                 issues=len(issues),pairing=dict(Counter(r['status'] for r in pair_rows)),filters=filt)
    if lean:
        summary['lean_report']=True
    write_text(report/'summary.json',js(summary))
    log(f"{report/('summary.json' if lean else 'index.html')}  {js(summary)}")
    return {'success':0,'empty':2,'partial':3}[status]
