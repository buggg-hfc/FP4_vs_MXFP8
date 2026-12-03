#!/usr/bin/env python3
"""Check this decoder against the capture's SHA-256-pinned reader on real sampled members."""
import argparse
import builtins
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from deepseek_numeric.archives import stream_groups
from deepseek_numeric.rawstats import iter_flat_chunks
from deepseek_numeric.reader import _load, infer_meta

READER_SHA = "a12db23f5037fbbfd35eb07c19dbea8d2e194a6c1fd76fa5eb31345a3ad01f2f"
REFERENCE = Path(__file__).resolve().parent / 'deepseek_numeric/reference/schema2_read_operands.py.txt'
TARGETS = {('attn.wq_a','weights.pt'), ('attn.wq_a','activation_grad.pt'),
           ('ffn.experts.down_proj','activation.pt')}
EXPECTED_ROLES = {
    ('bf16','attn.wq_a','weights.pt'): {'forward'},
    ('bf16','attn.wq_a','activation_grad.pt'): {'dgrad_and_wgrad'},
    ('mxfp8','attn.wq_a','weights.pt'): {'forward','dgrad'},
    ('mxfp8','attn.wq_a','activation_grad.pt'): {'dgrad','wgrad'},
    ('bf16','ffn.experts.down_proj','activation.pt'): {'forward','wgrad'},
    ('mxfp8','ffn.experts.down_proj','activation.pt'): {'forward','wgrad'},
}
RUNS = ('bf16','mxfp8')
CHUNK = 262144


def restore_for_reference(stored):
    """Unpack contiguous archived bytes into the recorded dtype and logical shape."""
    import torch
    raw = stored['raw']
    dtype = getattr(torch, str(stored['dtype']).removeprefix('torch.'), None)
    if not isinstance(dtype,torch.dtype) or raw.dtype != torch.uint8 or raw.device.type != 'cpu':
        raise ValueError('restore 需要 CPU uint8 原始存储及有效的逻辑 dtype')
    size = torch.empty((),dtype=dtype).element_size()
    shape = tuple(stored['shape'])
    if math.prod(shape)*size != raw.numel():
        raise ValueError('restore 的逻辑字节数与记录不一致')
    return raw.contiguous().reshape(-1).view(dtype).reshape(shape)


def load_official_decode():
    """Only run the fixed, previously reviewed source packaged with this tool."""
    orig = REFERENCE.read_bytes()
    if hashlib.sha256(orig).hexdigest() != READER_SHA:
        raise ValueError('随包读取器字节与采集报告的 SHA-256 不符')
    operand_dump = SimpleNamespace(restore=restore_for_reference)
    def import_reference(name, globals=None, locals=None, fromlist=(), level=0):
        if name=='operand_dump' and level==0:
            return operand_dump
        return builtins.__import__(name, globals, locals, fromlist, level)
    namespace = {'__name__':'pinned_schema2_reference',
                 '__builtins__':{**vars(builtins),'__import__':import_reference}}
    exec(compile(orig,str(REFERENCE),'exec'),namespace)
    return namespace['decode']


def compare_arrays(reference, actual):
    if tuple(reference.shape)!=tuple(actual.shape):
        return {'status':'fail','reason':'形状不一致','expected_shape':list(reference.shape),
                'actual_shape':list(actual.shape)}
    mismatch = finite_count = 0
    max_finite_abs = 0.
    for left, right in zip(iter_flat_chunks(reference,CHUNK),iter_flat_chunks(actual,CHUNK)):
        is_same=(left==right) | (np.isnan(left)&np.isnan(right))
        is_same &= ~((left==0)&(right==0)&(np.signbit(left)!=np.signbit(right)))
        mismatch+=int(np.count_nonzero(~is_same))
        finite=np.isfinite(left)&np.isfinite(right)
        finite_count+=int(np.count_nonzero(finite))
        if np.any(finite):
            error=np.abs(left[finite].astype(np.float64)-right[finite].astype(np.float64))
            max_finite_abs=max(max_finite_abs,float(error.max()))
    return {'status':'fail' if mismatch else 'pass','shape':list(reference.shape),
            'numel':math.prod(reference.shape),'mismatch_count':mismatch,
            'finite_pairs':finite_count,'max_finite_abs_difference':max_finite_abs if finite_count else None}


def grouped_event(record, meta):
    if record.get('scale') is None:
        return None
    producer_id=record['provenance']['producer_id']
    matches=[e for e in meta['producer_events'] if e['id']==producer_id]
    if len(matches)!=1:
        raise ValueError('未找到唯一 producer event')
    event=matches[0]
    if event['op']=='npu_grouped_dynamic_mx_quant' or event.get('group_ends') is not None:
        return event
    return None


def active_reference(ref, record, event):
    """The reference returns full capacity. Derive the live consumer slice independently."""
    ends=event.get('group_ends')
    if ends is None:
        ends=restore_for_reference(record['group_list']).reshape(-1).tolist()
    ends=list(map(int,ends))
    origin=tuple(event['payload']['shape'])
    transform=record['provenance']['payload_transform']
    axes=list(range(len(origin))) if transform=='reshape_or_identity' else list(transform)
    consumer=tuple(origin[i] for i in axes)
    if consumer!=tuple(ref.shape):
        raise ValueError('分组选取的 consumer reshape 改变了 token 轴，无法独立裁剪')
    live=ends[-1] if ends else 0
    if not 0<=live<=origin[0] or any(a>b for a,b in zip([0]+ends,ends)):
        raise ValueError('group_ends 不是有效累积边界')
    return ref.narrow(axes.index(0),0,live)


def reference_ordinary_active(ref, record, row_axis):
    values=restore_for_reference(record['group_list']).reshape(-1).tolist()
    form=record.get('consumer',{}).get('arguments',{}).get('group_list_type',0)
    if form==1:
        if any(int(n)<0 for n in values):
            raise ValueError('group count 小于零')
        live=sum(map(int,values))
    elif form==0:
        if any(a>b for a,b in zip([0]+values,values)):
            raise ValueError('group ends 非单调')
        live=int(values[-1]) if values else 0
    else:
        raise ValueError(f'无法独立验证 group_list_type={form}')
    if not 0<=live<=ref.shape[row_axis]:
        raise ValueError('group_list 超出保存的 token 容量')
    return ref.narrow(row_axis,0,live)


def check_record(record, meta, decode_ref, max_elements, *, expert_activation=False):
    import torch
    from deepseek_numeric.schema2_decode import decode_record
    detail={k:record.get(k) for k in ('phase','consumer_role','call_id')}
    if record.get('skipped'):
        return {**detail,'status':'skipped','reason':'采集端标记 skipped'}
    if math.prod(record['payload']['shape'])>max_elements:
        return {**detail,'status':'capped','reason':'超过 --max-elements'}
    grouped=grouped_event(record,meta)
    detail.update(grouped=grouped is not None,has_scale=record.get('scale') is not None,payload_dtype=record['payload']['dtype'],
                  storage_dtype=str(record['payload']['raw'].dtype),
                  original_shape=list(record['payload']['shape']))
    reference=decode_ref(record,meta)
    if record.get('scale') is not None:
        reference=reference.to(torch.bfloat16)
    row_axis=None
    if expert_activation:
        # This command samples down_proj/activation.pt with two observed consumer layouts.
        if record['consumer_role'] not in ('forward','wgrad'):
            raise ValueError('需为该专家激活 consumer_role 确认 token 轴')
        row_axis=1 if record['consumer_role']=='wgrad' else 0
    if grouped is not None:
        reference=active_reference(reference,record,grouped)
    elif row_axis is not None:
        reference=reference_ordinary_active(reference,record,row_axis)
    actual,_=decode_record(record,meta,chunk=CHUNK,row_axis=row_axis)
    return {**detail,**compare_arrays(reference,actual)}


def target_path(name, step, layer, rank):
    file=PurePosixPath(name)
    target=(file.parent.name,file.name)
    if target not in TARGETS:
        return None
    ident=infer_meta(name)
    if (ident.get('rank') is None or ident.get('step')!=step or ident.get('layer')!=layer
            or rank is not None and ident['rank']!=rank or ident.get('run') not in RUNS):
        return None
    return ident['run'],ident['rank'],target


def verify(root, work, step, layer, rank, max_elements):
    decode_ref=load_official_decode()
    files=[]
    visited={run:set() for run in RUNS}
    chosen_rank={run:rank for run in RUNS}
    def selected(name):
        entry=target_path(name,step,layer,rank)
        if entry is None:
            return False
        run,r,which=entry
        return which not in visited[run] and chosen_rank[run] in (None,r)
    for group in stream_groups(root,work_dir=work,path_filter=selected):
        owner=infer_meta(group.name)['run']
        if owner in visited and visited[owner]==TARGETS:
            continue
        with closing(iter(group)) as members:
            for member in members:
                if not selected(member.name):
                    continue
                run,r,target=target_path(member.name,step,layer,rank)
                chosen_rank[run]=r
                item={'run':run,'rank':r,'path':member.name,'records':[]}
                visited[run].add(target)
                files.append(item)
                print(f'核对 {member.name}',flush=True)
                try:
                    with member.open() as src:
                        obj=_load(member.name,src)
                        identity=obj['identity']
                        if (obj['schema_version']!=2 or identity['step']!=step or identity['layer']!=layer
                                or identity['rank']!=r or identity['precision']!=run or identity['module']!=target[0]):
                            raise ValueError('核心文件身份与路径不一致')
                        if not isinstance(obj.get('metadata'),dict) or not isinstance(obj.get('records'),list):
                            raise ValueError('核心文件缺少嵌入 metadata 或 records')
                        for index,rec in enumerate(obj['records']):
                            try:
                                result=check_record(rec,obj['metadata'],decode_ref,max_elements,
                                                    expert_activation=target==('ffn.experts.down_proj','activation.pt'))
                            except (KeyError,IndexError,OSError,ArithmeticError,TypeError,ValueError,RuntimeError,AssertionError) as e:
                                result={'status':'fail','reason':f'{type(e).__name__}: {e}'}
                            item['records'].append({'index':index,**result})
                        del obj
                except (KeyError,IndexError,OSError,ArithmeticError,ValueError,TypeError,RuntimeError) as e:
                    item['error']=f'{type(e).__name__}: {e}'
                if all(v==TARGETS for v in visited.values()) or owner==run and visited[run]==TARGETS:
                    break
        if all(v==TARGETS for v in visited.values()):
            break
    recs=[r for f in files for r in f['records']]
    missing={run:sorted('/'.join(p) for p in TARGETS-v) for run,v in visited.items()}
    missing_roles={}
    for item in files:
        file=PurePosixPath(item['path'])
        expected=EXPECTED_ROLES[item['run'],file.parent.name,file.name]
        covered={r['consumer_role'] for r in item['records'] if r['status']=='pass' and r.get('numel',0)>0
                 and r.get('has_scale')==(item['run']=='mxfp8')}
        if expected-covered:
            missing_roles[item['path']]=sorted(expected-covered)
    failed=any('error' in f for f in files) or any(r['status']=='fail' for r in recs)
    grouped_checked=any(r['status']=='pass' and r.get('grouped') and r.get('numel',0)>0 for r in recs)
    incomplete=(any(missing.values()) or bool(missing_roles) or any(r['status']=='capped' for r in recs) or
                any(not any(r['status']=='pass' and r.get('numel',0)>0 for r in f['records']) for f in files) or not grouped_checked)
    status='fail' if failed else ('partial' if incomplete else 'pass')
    return {'status':status,'reader_sha256':READER_SHA,
            'restore_source':'toolkit byte view for operand_dump.restore',
            'comparison':'FP8×E8M0 解码后舍入 BF16；原生 BF16 按记录恢复。分组量化按有效 token 截取。',
            'step':step,'layer':layer,'selected_rank_by_run':chosen_rank,'max_elements':max_elements,
            'grouped_scale_checked':grouped_checked,'missing_targets':missing,
            'missing_checked_roles':missing_roles,'files':files}


def main():
    p=argparse.ArgumentParser(description='在实际 CPU 数据上逐元素对照归档官方 schema2 解码器')
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path,help='输出 JSON 文件')
    p.add_argument('--work-dir',type=Path)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--rank',type=int,help='默认每个运行分别选择首个匹配 rank')
    p.add_argument('--max-elements',type=int,default=24_000_000,help='每个记录的官方解码元素上限')
    args=p.parse_args()
    root,out=args.root.expanduser().resolve(),args.out.expanduser().resolve()
    work=(args.work_dir or out.parent/'work').expanduser().resolve()
    if not root.is_dir() or root==work or root in work.parents or root==out or root in out.parents:
        p.error('请输入有效数据目录且将 out/work-dir 指向数据集之外')
    if args.max_elements<=0:
        p.error('--max-elements 必须大于零')
    if not __debug__:
        p.error('官方读取器使用 assert，请使用未开启 -O 的 Python')
    import torch
    out.parent.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(),tempfile.TemporaryDirectory(dir=work,prefix='schema2-check-') as temp:
        report=verify(root,Path(temp),args.step,args.layer,args.rank,args.max_elements)
    with tempfile.NamedTemporaryFile(dir=out.parent,prefix='.'+out.name+'.',encoding='utf8',mode='w',delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.close()
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{report['status'].upper()}  {out}")
    return {'pass':0,'partial':2,'fail':1}[report['status']]


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ImportError,ValueError,OSError,RuntimeError) as e:
        print(f'验证未完成：{e}',file=sys.stderr)
        sys.exit(1)
