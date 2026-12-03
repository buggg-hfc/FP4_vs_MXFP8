"""Stream the capture archives, index provenance, and compare compatible tensor leaves."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from contextlib import ExitStack, closing
import csv
import fnmatch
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

from .archives import stream_groups
from .dashboard import render_dashboard
from .pairmetrics import pair_stats
from .rawstats import raw_stats
from .replay import replay_pairs
from .reader import infer_meta, iter_tensors, supported_path
from .temporal import temporal_stats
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
    tmp = path.with_suffix('.csv.partial')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: js(v) if isinstance(v, (dict, list, tuple)) else v for k,v in row.items()})
    tmp.replace(path)


def signatures(root):
    # Size/mtime source signatures are used for local resume, not as cryptographic validation.
    files = []
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
        for name in sorted(names):
            if name.startswith('.'):
                continue
            path = Path(base) / name
            stat = path.stat()
            files.append((path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns))
    return digest('capture-index-3', str(root), files)


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def inventory(root, out, work, fresh=False):
    index_path = out / 'inventory.json'
    stamp = signatures(root)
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
            if m.name.lower().endswith('.json') and m.size <= 12*1024**2:
                try:
                    with m.open() as f:
                        docs[m.name] = json.loads(f.read().decode('utf-8-sig'))
                except (UnicodeError, ValueError) as e:
                    notes.append(dict(path=m.name, reason=f'JSON: {e}'))
    index = dict(signature=stamp, entries=entries, documents=docs, issues=notes)
    write_text(index_path, js(index))
    csv_table(out/'members.csv', [
        dict(path=e['path'], bytes=e['bytes'], **infer_meta(e['path'])) for e in entries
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


SAMPLE_EVIDENCE = {'sample_id','sample_ids','sample_ids_hash','sample_ids_sha256','batch_uid'}
TOKEN_EVIDENCE = {'token_ids','token_ids_hash','token_ids_sha256'}
ROUTE_EVIDENCE = {'route_indices','route_indices_sha256','route_ids','expert_token_indices',
                  'expert_permutation','permutation_sha256'}


def alignment(ref, est, args):
    a, b = ref.get('identity_evidence',{}), est.get('identity_evidence',{})
    fields = a.keys() & b.keys()
    if any(a[k] != b[k] for k in fields):
        return False,'记录的样本、token 或路由标识冲突'
    if ref['shape'] != est['shape']:
        return False,'shape 不一致'
    if ref['role'] in ('W','dW'):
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
    def __init__(self,out,settings):
        self.out=out
        self.report=out/'report'
        self.report.mkdir(parents=True,exist_ok=True)
        self.cache=out/'.state'/settings
        self.cache.mkdir(parents=True,exist_ok=True)

    def cached(self,key):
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
        write_text(self.cache/(key+'.json'),js(rec))
        return rec


def parameters(args):
    return dict(chunk_size=args.chunk_size,sample_size=args.sample_size,seed=args.seed)


def process(args,idx,root,out,work,rules):
    docs=idx['documents']
    filt={f:values(getattr(args,k)) for f,k in [('step','steps'),('rank','ranks'),('layer','layers'),
              ('component','components'),('role','roles'),('expert','experts'),('microbatch','microbatches'),
              ('run','runs')]}
    version=digest('analysis-v1.1',idx['signature'],rules,parameters(args))
    store=Results(out,version)
    records, issues, lookup = {},list(idx['issues']),defaultdict(lambda:defaultdict(list))
    candidates, fingerprints = set(),{}
    for e in idx['entries']:
        p=e['path']
        if not supported_path(p) or not fnmatch.fnmatchcase(p,args.path_glob):
            continue
        m=infer_meta(p,metadata=sidecar(p,docs))
        # Nested roles, experts, and components may only be present in TensorDict keys.
        overridden=any(fnmatch.fnmatchcase(p,r.get('path','*')) for r in rules)
        if not overridden and not permitted(m,{k:v for k,v in filt.items() if k in ('run','step','rank','layer','microbatch') and m.get(k) not in (None,'unknown')}):
            continue
        candidates.add(p)
        fingerprints[p]=e['fingerprint']
    raw_only=args.raw_only or (len(filt['run'])==1 and filt['run'][0] in ('bf16','mxfp8'))
    log(f'候选成员 {len(candidates)}；开始读取张量。')
    for p,doc in docs.items():
        for rec in ([doc] if p.startswith('@observed/') else report_records(p,doc)):
            if permitted(rec,{k:v for k,v in filt.items() if k in ('step','run')}) and not any(filt[k] for k in ('role','rank','component','layer','expert','microbatch')):
                records[rec['id']]=rec
    audit, pending, paired, tparts = {},{}, {},{}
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
        prefixes={str(parent) for name in candidates for parent in PurePosixPath(name).parents}
        groups=[g for g in groups if g.name in prefixes or g.name in candidates]
        def save_pair(k,rr,yy,ref,val):
            reason=audit[k]
            key=digest(version,'pair',rr['id'],yy['id'],reason)
            pr=store.cached(key)
            if pr is None:
                pr=store.add(key,{**{d:rr.get(d) for d in (*DIMS,'name','key','pair_id')},
                    'kind':'pair','run':'paired','dtype':rr['dtype']+'/'+yy['dtype'],'shape':rr['shape'],
                    'path':rr['path'],'estimate_path':yy['path'],'ref_id':rr['id'],'estimate_id':yy['id'],
                    'alignment':reason},pair_stats(ref,val,logits=rr['role']=='logits',**parameters(args)))
            records[key]=pr
            paired[k]=key
            if args.temporal and rr['role']=='dW' and rr.get('step') is not None:
                try:
                    tparts[k]=(dcache.put(rr['id'],ref),dcache.put(yy['id'],val))
                except OSError as e:
                    raise OSError('时间累计输入暂存空间不足，请增大 --temporal-cache-gib 或按层、rank、组件分批。') from e

        def invalidate(k, reason):
            excluded_keys.add(k)
            deferred.pop(k,None)
            audit[k]=reason
            spool.drop(pending.pop(k,None))
            if k in paired:
                records.pop(paired.pop(k),None)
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
                raw=store.add(source_key,dict(meta,kind='raw'),stats)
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
                issues.extend(file_issues)
                if counts['members']%args.progress_every==0 or counts['members']==len(candidates):
                    log(f"{counts['members']}/{len(candidates)} 个成员，{counts['tensor']} 个张量，"
                        f"{len(paired)} 对，暂存 {spool.used/2**30:.2f} GiB")
                if counts['members']==len(candidates):
                    break
        if counts['members']!=len(candidates):
            raise ValueError('扫描成员数与清单不一致，请检查输入是否变化并使用 --refresh-inventory')
        for value in pending.values():
            spool.drop(value)
        if deferred:
            log(f'缓存上限触发，分批回读 {len(deferred)} 个已确认匹配的张量对。')
            replay_pairs(root,list(deferred.values()),work_dir=work,budget=spool.budget,rules=rules,
                         metadata_for=lambda p:sidecar(p,docs),spool=spool,on_pair=save_pair)
        if args.temporal and tparts:
            groups_t=defaultdict(list)
            for k in tparts:
                groups_t[k[1:]].append(k)
            for series, keys in groups_t.items():
                keys=sorted(keys,key=lambda k:k[0])
                series_id=digest(version,'temporal',series,[paired[k] for k in keys])
                target=None
                if args.keep_latest:
                    target=out/'latest_dW'/(series_id+'.npy')
                    target.parent.mkdir(parents=True,exist_ok=True)
                def observations():
                    for k in keys:
                        a,b=tparts[k]
                        yield k[0],dcache.get(a),dcache.get(b)
                try:
                    result=temporal_stats(observations(),work_dir=work,chunk_size=args.chunk_size,
                            expected_steps=args.expected,save_latest=target)
                    for k, rec in zip(keys,result):
                        base={d:v for d,v in records[paired[k]].items() if d not in ('metrics','chart_keys','chart_js')}
                        ident=digest(series_id,k[0])
                        records[ident]={**base,**rec,'kind':'temporal','id':ident,'run':'paired',
                           'latest_file':str(target.relative_to(out)) if target else None}
                except (ValueError,ArithmeticError) as e:
                    issues.append(dict(path=records[paired[keys[0]]]['path'],reason=f'时间累计跳过 {e}'))
                for k in keys:
                    for item in tparts[k]:
                        dcache.drop(item)
    pair_rows=[]
    for k,row in lookup.items():
        rids=row.get('bf16',[]); vids=row.get('mxfp8',[])
        pair_rows.append(dict(**dict(zip(DIMS,k)),name=records[(rids or vids)[0]]['name'],
            status='paired' if k in paired else 'skipped',reason=audit.get(k,'缺少另一运行对应张量'),
            bf16_ids=rids,mxfp8_ids=vids,bf16_paths=[records[i]['path'] for i in rids],
            mxfp8_paths=[records[i]['path'] for i in vids]))
    report=store.report
    all_records=list(records.values())
    csv_table(report/'pairing.csv',pair_rows,('status','reason',*DIMS,'name'))
    csv_table(report/'issues.csv',issues,('path','key','reason'))
    flat=[{**{k:v for k,v in r.items() if k not in ('metrics','chart_js','charts','chart_keys')},**r['metrics']} for r in all_records]
    csv_table(report/'metrics.csv',flat,('kind','run',*DIMS,'name','dtype','shape'))
    write_text(report/'records.jsonl',''.join(js(r)+'\n' for r in all_records))
    coverage=defaultdict(lambda:Counter(tensors=0,elements=0))
    for rec in all_records:
        if rec['kind']=='raw':
            slot=coverage[tuple(rec.get(d) for d in ('run','step','role','component','dtype','representation'))]
            slot['tensors']+=1
            slot['elements']+=int(np.prod(rec['shape'],dtype=object))
    csv_table(report/'coverage.csv',[{**dict(zip(('run','step','role','component','dtype','representation'),k)),**v}
            for k,v in coverage.items()],('run','step','role','component','dtype','representation','tensors','elements'))
    render_dashboard(report,all_records)
    summary=dict(members=counts['members'],candidate_members=len(candidates),kinds=dict(Counter(r['kind'] for r in all_records)),
                 issues=len(issues),pairing=dict(Counter(r['status'] for r in pair_rows)),filters=filt)
    write_text(report/'summary.json',js(summary))
    log(f"{report/'index.html'}  {js(summary)}")
    return 0 if counts['tensor'] else 2
