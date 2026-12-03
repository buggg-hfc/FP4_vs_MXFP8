#!/usr/bin/env python3
"""Reconstruct local FP32 linear-operation outputs from Schema 2 consumer operands."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from deepseek_numeric.archives import stream_groups
from deepseek_numeric.dashboard import render_dashboard
from deepseek_numeric.pairmetrics import pair_stats
from deepseek_numeric.pipeline import alignment, csv_table, digest, js, write_text
from deepseek_numeric.rawstats import raw_stats
from deepseek_numeric.reader import iter_tensors
from deepseek_numeric.temporal import temporal_stats


DENSE = {'attn.wq_a', 'attn.wq_b'}
EXPERT = {'ffn.experts.gate_up_proj', 'ffn.experts.down_proj'}
ROLES = {'weights.pt':'W', 'activation.pt':'A', 'activation_grad.pt':'dY'}
DIRECTIONS = {'Y':'forward', 'dX':'dgrad', 'dW':'wgrad'}
RUNS = ('bf16','mxfp8')
TARGET = re.compile(r'(?:^|/)(bf16|mxfp8)/module_dump/step_(\d+)/rank_(\d+)/layer_(\d+)/([^/]+)/([^/]+)$')


@dataclass
class Operand:
    values: np.ndarray
    full_shape: tuple[int, int]
    meta: dict
    fallback: bool


def applications(meta):
    """Map the recorded consumer orientation to a left or right standard matrix."""
    role, usage = meta['role'], meta['consumer_role']
    dense = meta['component'] in DENSE
    native_dense = dense and meta['run'] == 'bf16'
    if (role,usage) == ('W','forward'):
        yield 'Y','right',False,False
        if native_dense:
            yield 'dX','right',True,True
    elif (role,usage) == ('W','dgrad'):
        yield 'dX','right',False,False
    elif (role,usage) == ('A','forward'):
        yield 'Y','left',False,False
        if native_dense:
            yield 'dW','left',True,True
    elif (role,usage) == ('A','wgrad'):
        yield 'dW','left',dense,False
    elif (role,usage) == ('dY','dgrad'):
        yield 'dX','left',False,False
    elif (role,usage) == ('dY','wgrad'):
        # MX attention consumes [N,T] here; grouped GEMM consumes [T,N].
        yield 'dW','right',dense,False
    elif (role,usage) == ('dY','dgrad_and_wgrad') and native_dense:
        yield 'dX','left',False,False
        yield 'dW','right',False,False


def collect_operand(slots, tensor, meta, rows, cols):
    if tensor.ndim != 2:
        raise ValueError(f"Expected single-expert or dense 2D operand, got {tuple(tensor.shape)}")
    source = {key:meta.get(key) for key in ('path','key','role','consumer_role','phase','call_id','expert',
              'record_index','source_dtype','dtype','identity_evidence','shape','representation','parameter_layout','consumer_op')}
    for direction,side,transpose,fallback in applications(meta):
        matrix = tensor.T if transpose else tensor
        full_shape = tuple(int(n) for n in matrix.shape)
        # Keep all contraction coordinates. Copy a compact slice to release mmap-backed inputs.
        selected = matrix[:rows,:] if side=='left' else matrix[:,:cols]
        if hasattr(selected,'detach'):
            selected = selected.detach().cpu().float().numpy()
        saved = np.array(selected, dtype=np.float32, order='C', copy=True)
        slots[(direction,side)].append(Operand(saved, full_shape,
            {**source,'transposed_for_gemm':transpose,'native_forward_reuse':fallback},fallback))


def _unique(slots,direction,side):
    options = slots.get((direction,side), [])
    best = [v for v in options if not v.fallback] or options
    if len(best) != 1:
        why = 'missing' if not best else 'multiple candidate calls'
        raise ValueError(f'{direction}: {side} operand {why} ({len(best)})')
    return best[0]


def reconstruct(slots,direction):
    a,b = _unique(slots,direction,'left'), _unique(slots,direction,'right')
    if a.full_shape[1] != b.full_shape[0]:
        raise ValueError(f"contraction shape differs: {a.full_shape} @ {b.full_shape}")
    if min(a.full_shape[0],b.full_shape[1])==0 or (a.full_shape[1]==0 and direction!='dW'):
        raise ValueError(f"empty expert group or operand: {a.full_shape} @ {b.full_shape}")
    if a.meta['phase'] == b.meta['phase'] and a.meta['call_id'] != b.meta['call_id']:
        raise ValueError(f"operand call_id differs within {a.meta['phase']}: "
                         f"{a.meta['call_id']} / {b.meta['call_id']}")
    evidence = {}
    for v in (a,b):
        for key,value in (v.meta['identity_evidence'] or {}).items():
            if key in evidence and evidence[key]!=value:
                raise ValueError(f'operand identity evidence conflicts within the run: {key}')
            evidence[key]=value
    weight_shape=None
    parameter_layout=None
    if direction=='dW':
        weight=_unique(slots,'Y','right')
        weight_shape=list(weight.full_shape)
        if weight_shape!=[a.full_shape[0],b.full_shape[1]]:
            raise ValueError(f'replayed dW coordinates disagree with actual forward parameter shape {weight_shape}')
        layouts=[v.meta['parameter_layout'] for v in (weight,a,b) if v.meta.get('parameter_layout') is not None]
        if layouts and any(layout!=layouts[0] for layout in layouts[1:]):
            raise ValueError('recorded parameter layout disagrees within one run')
        parameter_layout=layouts[0] if layouts else None
    with np.errstate(over='ignore',invalid='ignore'):
        output = a.values @ b.values
    return output, dict(full_shape=[a.full_shape[0],b.full_shape[1]],reduction_size=a.full_shape[1],
                        left=a.meta,right=b.meta,identity_evidence=evidence,weight_shape=weight_shape,parameter_layout=parameter_layout)


def candidate(path, args, steps):
    m=TARGET.search(path)
    if m is None or m[6] not in ROLES or m[5]!=args.component:
        return None
    step, rank, layer=map(int,m.groups()[1:4])
    if step not in steps or (rank,layer)!=(args.rank,args.layer):
        return None
    return m[1],step,m[6]


def read_inputs(args, steps, issues):
    """Visit each branch once. Yield each requested run/step as soon as its three files are read."""
    slots=defaultdict(lambda: defaultdict(list))
    found=defaultdict(set)
    available=defaultdict(set)
    completed=set()
    requested={(run,step) for run in RUNS for step in steps}

    def wanted(name):
        return candidate(name,args,steps) is not None

    def complete(run):
        return all((run,step) in completed for step in steps)

    def group_result(run,step):
        loc=(run,step)
        missing = sorted(set(ROLES)-found[loc])
        if missing:
            issues.append({'run':run,'step':step,'reason':'missing core files','files':missing})
        if args.expert is not None and args.expert not in available[loc]:
            issues.append({'run':run,'step':step,'reason':f'global expert {args.expert} unavailable',
                           'seen_global_expert_ids':sorted(available[loc])})
        return run,step,slots.pop(loc,{})

    for group in stream_groups(args.root,work_dir=args.work_dir,path_filter=wanted):
        outer=PurePosixPath(group.name).name.split('.')[0]
        if outer in RUNS and complete(outer):
            continue
        with closing(iter(group)) as entries:
            for member in entries:
                match=candidate(member.name,args,steps)
                if match is None:
                    continue
                run,step,filename=match
                loc=(run,step)
                if filename in found[loc]:
                    raise ValueError(f'duplicate core file in {run} step {step}: {filename}')
                found[loc].add(filename)
                file_slots=defaultdict(list)
                old_issues=len(issues)
                try:
                    with member.open() as src:
                        for meta,arr in iter_tensors(member.name,src,issues=issues):
                            if meta.get('schema_version') != 2:
                                raise ValueError(f'Expected Schema 2: {member.name}')
                            if (meta.get('run'),meta.get('step'),meta.get('rank'),meta.get('layer'),
                                meta.get('component'),meta.get('role')) != (
                                    run,step,args.rank,args.layer,args.component,ROLES[filename]):
                                raise ValueError('path and embedded record identity differ')
                            if meta.get('microbatch') != args.microbatch:
                                continue
                            eid=meta.get('expert')
                            if eid is not None:
                                available[loc].add(eid)
                            if eid==args.expert:
                                collect_operand(file_slots,arr,{**meta,'path':member.name},args.rows,args.cols)
                    if len(issues)==old_issues:
                        for key,items in file_slots.items():
                            slots[loc][key].extend(items)
                    else:
                        issues.append({'path':member.name,'reason':'incomplete operand file; excluded from GEMM'})
                except (ValueError,TypeError,KeyError,EOFError,RuntimeError) as err:
                    issues.append({'path':member.name,'reason':str(err)})
                if len(found[loc])==len(ROLES):
                    completed.add(loc)
                    yield group_result(*loc)
                if completed==requested or (outer in RUNS and complete(outer)):
                    break
        if completed==requested:
            break
    for run,step in sorted(requested-completed):
        yield group_result(run,step)


def comparable(bf,mx,args,reason_opts,direction=None):
    if bf['full_shape']!=mx['full_shape']:
        return False,'完整输出维度不同'
    if direction=='dW':
        if bf['weight_shape']!=mx['weight_shape'] or bf['parameter_layout']!=mx['parameter_layout']:
            return False,'两条轨迹的权重局部分片形状或声明的参数布局不同'
        if getattr(args,'dw_comparison','matched-rows')=='training-trajectories':
            return True,'各自训练轨迹在同一局部权重坐标的梯度差；两边分别归约其实际 token'
    if bf['reduction_size']!=mx['reduction_size']:
        return False,'归约维度不同'
    def as_alignment(item):
        # Even dW depends on the token cohort in its contracted dimension.
        return dict(role='A',shape=item['full_shape'],expert=args.expert,component=args.component,
                    identity_evidence=item['identity_evidence'])
    return alignment(as_alignment(bf),as_alignment(mx),reason_opts)


def output_row(identity,direction):
    return {**identity,'role':direction,'consumer_role':DIRECTIONS[direction],
            'phase':'forward' if direction=='Y' else 'backward','representation':'derived_fp32_gemm',
            'name':f'局部 FP32 回放 {direction}','dtype':'float32','schema_version':2}


def weight_coordinates(results):
    # dW rows/columns are (input features, output features), independent of tokens per step.
    # Check both branches' selected views so mixed metadata cannot silently alter coordinates.
    signature=[]
    for run in RUNS:
        entry=results['dW'][run]
        views=[tuple(entry[key].get(f) for f in ('role','consumer_role','transposed_for_gemm',
                                                  'native_forward_reuse','expert','consumer_op'))
               for key in ('left_operand','right_operand')]
        signature.append((entry['full_output_shape'],entry['output_slice'],entry['parameter_layout'],views))
    return signature


def temporal_dw(args,steps,results,pairing,values,identity,rows):
    coordinates=None
    observed=[]
    skipped={}
    for step in steps:
        pair=pairing[step]['dW']
        if pair['status']!='paired':
            skipped[step]=pair['reason']
            continue
        current=weight_coordinates(results[step])
        if coordinates is None:
            coordinates=current
        elif coordinates!=current:
            skipped[step]='dW 的完整参数形状、输出切片或消费视图与首个纳入步骤不同'
            continue
        observed.append(step)

    def pairs():
        for step in observed:
            yield (step, *(np.load(values[step,run,'dW'],mmap_mode='r') for run in RUNS))

    stats_only = getattr(args, 'stats_only', False)
    sum_path = None if stats_only else args.out/'dW_signed_sum.npy'
    mean_path = (args.out/'dW_signed_mean.npy' if not stats_only and
                 getattr(args, 'save_temporal_mean', False) else None)
    def distribution(tensor):
        return raw_stats(tensor, chunk_size=args.chunk_size, sample_size=args.sample_size, seed=42)

    stats=temporal_stats(pairs(),work_dir=args.work_dir,expected_steps=steps,chunk_size=args.chunk_size,
                         save_latest=sum_path,save_mean=mean_path,profile_final=distribution if stats_only else None)
    for item in stats:
        rows.append({**output_row(identity,'dW'),**item,'kind':'temporal','run':'paired',
                     'name':'局部 dW 逐元素跨步有符号和','id':digest('gemm-time',identity,item['step'])})
    prefixes = [{**{k:v for k,v in item.items() if k not in ('metrics', 'charts', 'temporal_profile')},
                 'metrics':{k:v for k,v in item['metrics'].items() if k.startswith('temporal_')}} for item in stats]
    return {'role':'dW','definition':'T = Σ_t (dW_MX,t − dW_BF,t), mean = T / matched_count',
            'requested_steps':steps,'matched_steps':observed,'skipped':skipped,
            'full_shape':coordinates[0][0] if observed else None, 'prefixes':prefixes,
            'sum_file':sum_path.name if stats and sum_path is not None else None,
            'mean_file':mean_path.name if stats and mean_path is not None else None}


def pair_outputs(arrays, geometry, args, policy, identity, step, direction, settings):
    bf, mx = (geometry[(step, run, direction)] for run in RUNS)
    ok, reason = comparable(bf, mx, args, policy, direction)
    audit = {'status':'paired' if ok else 'skipped', 'reason':reason}
    if direction == 'dW':
        left, right = bf['identity_evidence'], mx['identity_evidence']
        shared = left.keys() & right.keys()
        audit.update(comparison=getattr(args, 'dw_comparison', 'matched-rows'),
                     token_reduction_counts=dict(zip(RUNS, [bf['reduction_size'], mx['reduction_size']])),
                     matching_row_evidence=sorted(k for k in shared if left[k] == right[k]),
                     conflicting_row_evidence=sorted(k for k in shared if left[k] != right[k]))
    if not ok:
        return audit, None
    ref, est = (arrays[run] for run in RUNS)
    return audit, {**output_row(dict(identity, step=step), direction),
                   'id':digest('derived', direction, identity, step, 'pair'), 'kind':'pair', 'run':'paired',
                   'shape':list(ref.shape), 'alignment':reason, 'comparison':audit.get('comparison','matched-rows'),
                   **pair_stats(ref, est, **settings)}


def run_replay(args):
    stats_only = getattr(args, 'stats_only', False)
    compact = getattr(args, 'bulk_compact', False)
    if stats_only and any((args.out / name).exists() for name in ('dW_signed_sum.npy', 'dW_signed_mean.npy')):
        raise ValueError('该输出目录含已保存的 dW 张量；请为 --stats-only 指定单独的输出目录')
    if stats_only and getattr(args, 'save_temporal_mean', False):
        raise ValueError('--stats-only 与 --save-temporal-mean 不能同时启用')
    args.out.mkdir(parents=True,exist_ok=True)
    args.work_dir.mkdir(parents=True,exist_ok=True)
    steps=sorted(getattr(args,'steps',None) or [args.step])
    rows,issues=[],[]
    status={step:{d:{} for d in DIRECTIONS} for step in steps}
    audit={step:{d:{'status':'skipped','reason':'该方向缺少某一运行的有效回放'} for d in DIRECTIONS} for step in steps}
    settings=dict(chunk_size=args.chunk_size,sample_size=args.sample_size,seed=42)
    identity={k:getattr(args,k) for k in ('rank','layer','microbatch','component','expert')}
    policy=SimpleNamespace(require_ids=True,aligned_rows=args.aligned_rows)
    time_report=None
    with tempfile.TemporaryDirectory(dir=args.work_dir) as temp:
        paths,geometry,paired_rows={},{},{}
        for run,step,slots in read_inputs(args,set(steps),issues):
            for direction in DIRECTIONS:
                try:
                    arr,detail=reconstruct(slots,direction)
                except ValueError as exc:
                    status[step][direction][run]={'status':'skipped','reason':str(exc)}
                    continue
                key=step,run,direction
                geometry[key]=detail
                label=output_row(dict(identity,step=step), direction)
                rows.append({**label,'run':run,'kind':'raw','shape':list(arr.shape),
                             'id':digest('derived',direction,identity,step,run),**raw_stats(arr,**settings)})
                status[step][direction][run]={'status':'computed','full_output_shape':detail['full_shape'],
                    'reported_shape':list(arr.shape),'reduction_size':detail['reduction_size'],
                    'output_slice':[[0,arr.shape[0]],[0,arr.shape[1]]],
                    'left_operand':detail['left'],'right_operand':detail['right'],
                    'parameter_layout':detail['parameter_layout'],'observed_forward_weight_shape':detail['weight_shape']}
                other = 'mxfp8' if run == 'bf16' else 'bf16'
                other_key = (step, other, direction)
                accumulate = direction == 'dW' and getattr(args, 'temporal', False)
                # Stage the first branch until its partner arrives. Score the second
                # directly from GEMM memory. Only aligned dWs are needed again.
                if other_key in paths:
                    peer = np.load(paths[other_key], mmap_mode='r', allow_pickle=False)
                    decision, pair = pair_outputs({run:arr, other:peer}, geometry, args, policy, identity,
                                                  step, direction, settings)
                    del peer
                    audit[step][direction] = decision
                    if pair is not None:
                        paired_rows[step,direction] = pair
                    if not (accumulate and pair is not None):
                        paths.pop(other_key).unlink()
                        del arr
                        continue
                dst=Path(temp)/f'{step}-{run}-{direction}.npy'
                np.save(dst,arr,allow_pickle=False)
                paths[key]=dst
                del arr
            del slots
        rows.extend(paired_rows[step,direction] for step in steps for direction in DIRECTIONS
                    if (step,direction) in paired_rows)
        if getattr(args,'temporal',False):
            for key in list(paths):
                step, _, direction = key
                if direction != 'dW' or audit[step][direction]['status'] != 'paired':
                    paths.pop(key).unlink()
            time_report=temporal_dw(args,steps,status,audit,paths,identity,rows)
    report={'kind':'local_fp32_gemm_replay','identity':identity,'precision':'float32',
            'interpretation':'分别使用两条训练轨迹保存的消费操作数进行 CPU FP32 GEMM。',
            'alignment_policy':'操作者声明行坐标一致' if args.aligned_rows else '逐行比较需要样本/路由对齐证据',
            'dw_comparison':getattr(args,'dw_comparison','matched-rows'),
            'requested_steps':steps,'step_results':{s:{'directional_results':status[s],'pairing':audit[s]} for s in steps},
            'temporal':time_report,'issues':issues,'stats_only':stats_only,
            'records':[r if compact or r.get('temporal_profile') else {k:v for k,v in r.items() if k!='charts'}
                       for r in rows]}
    if len(steps)==1:
        step=steps[0]
        report.update(identity=dict(identity,step=step),directional_results=status[step],pairing=audit[step])
    # Remove stale signed tensors only if this directory's prior replay manifest owned them.
    prev=args.out/'replay.json'
    if prev.exists():
        previous=json.loads(prev.read_text(encoding='utf-8')).get('temporal') or {}
        for field,filename in [('sum_file','dW_signed_sum.npy'),('mean_file','dW_signed_mean.npy')]:
            if previous.get(field)==filename and (time_report or {}).get(field)!=filename:
                (args.out/filename).unlink(missing_ok=True)
    write_text(prev,js(report))
    if compact:
        return 0 if rows else 2
    csv_table(args.out/'metrics.csv',[{**{k:v for k,v in r.items() if k not in ('charts','metrics')},**r['metrics']}
                                      for r in rows],first=('kind','run','role','step','shape'))
    render_dashboard(args.out,rows)
    for step in steps:
        for direction,result in status[step].items():
            print('step',step,direction, *(f'{r}={v["status"]}' for r,v in result.items()),
                  'pair='+audit[step][direction]['status'])
    print(args.out/'replay.json',flush=True)
    return 0 if rows else 2


def steps_arg(text):
    try:
        values=[int(x) for x in text.split(',')]
        if min(values)<0 or len(values)!=len(set(values)):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError('steps 需要使用逗号分隔的不重复非负整数') from None
    return sorted(values)


def main():
    cli=argparse.ArgumentParser(description='从实际消费的操作数回放单层、单 rank 的局部 FP32 GEMM')
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--work-dir',type=Path)
    schedule=cli.add_mutually_exclusive_group(required=True)
    schedule.add_argument('--step',type=int,help='一个采样步骤')
    schedule.add_argument('--steps',type=steps_arg,help='逗号分隔的采样步骤，如 1,15,30')
    cli.add_argument('--temporal',action='store_true',help='统计已对齐 dW 的逐元素有符号累计和与均值')
    cli.add_argument('--stats-only',action='store_true',help='仅保留统计和分布图；临时张量在 --work-dir 中，建议选择 tmpfs')
    cli.add_argument('--save-temporal-mean',action='store_true',help='另存跨已配对步骤的逐元素 dW 均值 .npy')
    cli.add_argument('--dw-comparison',choices=('matched-rows','training-trajectories'),default='matched-rows',
                     help='dW 默认要求同 token/路由；training-trajectories 比较两轨迹各自归约后的同坐标参数梯度')
    for field in ('rank','layer'):
        cli.add_argument('--'+field,type=int,required=True)
    cli.add_argument('--microbatch',type=int,default=0)
    cli.add_argument('--component',choices=sorted(DENSE|EXPERT),required=True)
    cli.add_argument('--expert',type=int,help='MoE 模块必须指定全局 expert ID')
    cli.add_argument('--rows',type=int,default=64,help='每个输出保留的前 N 行')
    cli.add_argument('--cols',type=int,default=64,help='每个输出保留的前 N 列')
    cli.add_argument('--full',action='store_true',help='计算完整局部输出，需要足够内存')
    cli.add_argument('--aligned-rows',action='store_true',help='已从外部核对相同样本和 token 顺序；MoE 还已核对路由/排列')
    cli.add_argument('--chunk-size',type=int,default=262144)
    cli.add_argument('--sample-size',type=int,default=131072)
    args=cli.parse_args()
    if (args.step is not None and args.step<0) or min(args.rank,args.layer,args.microbatch)<0 or (args.expert is not None and args.expert<0):
        cli.error('step、rank、layer、microbatch 和 expert 需为非负整数')
    if (args.component in EXPERT)!=(args.expert is not None):
        cli.error('专家模块必须提供 --expert，attention 模块无需指定专家')
    if min(args.rows,args.cols,args.chunk_size,args.sample_size)<1:
        cli.error('rows、cols、chunk-size、sample-size 必须为正整数')
    if args.save_temporal_mean and not args.temporal:
        cli.error('--save-temporal-mean 需要 --temporal')
    if args.full:
        args.rows=args.cols=None
    args.root=args.root.expanduser().resolve()
    args.out=args.out.expanduser().resolve()
    args.work_dir=(args.work_dir or args.out/'work').expanduser().resolve()
    if not args.root.exists():
        cli.error('找不到输入目录')
    if any(p==args.root or args.root in p.parents for p in (args.out,args.work_dir)):
        cli.error('请将输出和工作目录置于数据集目录之外')
    return run_replay(args)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (OSError,ValueError,ImportError,KeyError,RuntimeError) as exc:
        sys.exit('回放未完成：'+str(exc))
