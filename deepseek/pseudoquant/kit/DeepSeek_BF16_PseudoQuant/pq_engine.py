"""Replay quantization schemes on the same captured BF16 GEMM inputs."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
import tempfile

import numpy as np

from deepseek_numeric.pipeline import digest
from deepseek_numeric.rawstats import raw_stats
from deepseek_numeric.reader import iter_tensors
from deepseek_numeric.temporal import _open_accumulator, _update, temporal_coordinate_key
from replay_gemm import applications
import pq_formats as formats
from pq_sft import sft_pair_stats


REGIONS = {'Y': 'fwd', 'dX': 'dgrad', 'dW': 'wgrad'}
USAGE = {'Y': 'forward', 'dX': 'dgrad', 'dW': 'wgrad'}
SOURCE_FILES = {'W':'weights.pt', 'A':'activation.pt', 'dY':'activation_grad.pt'}
LAYOUT_FIELDS = ('parameter_layout','identity_evidence','shape','schema_version','microbatch',
                 'call_id','record_index','consumer_row_axis','consumer_op','consumer_role',
                 'phase','role','key','path','step','layer','rank','component','expert')


@dataclass
class View:
    data: object
    meta: dict
    fallback: bool


@dataclass
class GemmStep:
    left: View | None
    right: View | None
    output: dict | None
    raw_reference: object = None


def _input_views(files, scope, issues):
    """Keep native, mmap-backed BF16 views; conversion to FP32 is deferred to the GEMM."""
    layer, rank, component = scope
    slots = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for step in sorted(files):
        for role, fname in SOURCE_FILES.items():
            path = (f'bf16.tar.zst/bf16/module_dump/step_{step:04d}/rank_{rank}/'
                    f'layer_{layer:02d}/{component}/{fname}')
            identity = dict(step=step,layer=layer,rank=rank,component=component,role=role)
            disk_path = files[step].get(role)
            notes = []
            try:
                if disk_path is None:
                    raise FileNotFoundError(f'缺少 {fname}')
                with Path(disk_path).open('rb') as src:
                    for meta, tensor in iter_tensors(path,src,issues=notes):
                        if (meta.get('run') != 'bf16' or meta.get('schema_version') != 2 or
                            meta.get('dtype') != 'bfloat16' or any(meta.get(k)!=v for k,v in identity.items())):
                            raise ValueError('原始操作数身份、数据类型或布局与 BF16 采集选择不符')
                        if tensor.ndim != 2:
                            raise ValueError('需要具有两个维度的密集或单专家操作数')
                        key = meta.get('expert'), meta['microbatch']
                        source = {k:meta.get(k) for k in LAYOUT_FIELDS}
                        source['path'] = path
                        for output, side, transpose, fallback in applications(meta):
                            val = tensor.T if transpose else tensor
                            slots[key][step][output,side].append(View(val,source,fallback))
            except (ValueError,KeyError,TypeError,EOFError,RuntimeError,FileNotFoundError) as err:
                notes.append(dict(path=path,reason=str(err)))
            for note in notes:
                declared = str(note.get('reason','')).startswith('Capture marked skipped:')
                issues.append({**identity,**note,'severity':'info' if declared else 'error',
                               'status':'capture_skipped' if declared else 'member_error'})
    return slots


def _select(slots, output, side):
    choices = slots.get((output,side), [])
    preferred = [v for v in choices if not v.fallback] or choices
    if len(preferred) != 1:
        raise ValueError(f'{output}/{side} 有 {len(preferred)} 个候选消费视图，无法唯一配对')
    return preferred[0]


def _evidence(*views):
    evidence = {}
    for v in views:
        for k,val in (v.meta.get('identity_evidence') or {}).items():
            if k in evidence and evidence[k] != val:
                raise ValueError('同一次 GEMM 的输入证据冲突：'+k)
            evidence[k] = val
    return evidence


def _build(step, source, output, base, issues):
    left, right = None, None
    try:
        left = _select(source,output,'left')
        right = _select(source,output,'right')
        if left.data.shape[1] != right.data.shape[0]:
            raise ValueError(f'GEMM 归约维不匹配 {left.data.shape} @ {right.data.shape}')
        if (left.meta['phase']==right.meta['phase'] and left.meta['call_id']!=right.meta['call_id']):
            raise ValueError('GEMM 的两个同阶段消费视图 call_id 不一致')
        shape = [int(left.data.shape[0]), int(right.data.shape[1])]
        meta = dict(base,step=step,role=output,shape=shape,identity_evidence=_evidence(left,right),
                    path=left.meta['path'], source_paths=[left.meta['path'],right.meta['path']],
                    source_keys=[left.meta['key'],right.meta['key']],parameter_layout=None,
                    consumer_op='local_gemm', reduction_size=int(left.data.shape[1]))
        if output=='dW':
            weight = _select(source,'Y','right')
            if shape != list(weight.data.shape):
                raise ValueError('dW 输出坐标与前向 W 的本地参数形状不一致')
            layouts=[v.meta['parameter_layout'] for v in (weight,left,right) if v.meta.get('parameter_layout') is not None]
            if layouts and any(l!=layouts[0] for l in layouts[1:]):
                raise ValueError('dW 操作数与前向 W 的参数分片布局不一致')
            meta['parameter_layout'] = layouts[0] if layouts else None
            # SFT wgrad uses dY.T @ A. Transpose its FP32 output back to the saved
            # [input_features, output_features] parameter slots. This preserves
            # the dY tensor-scale assignment and the exact 00,01,10 addition order.
            left, right = View(right.data.T,right.meta,right.fallback), View(left.data.T,left.meta,left.fallback)
        return GemmStep(left,right,meta)
    except ValueError as err:
        issues.append(dict(base,step=step,role=output,severity='error',status='replay_error',reason=str(err)))
        return None


def _dtype(x):
    return str(x.dtype).removeprefix('torch.')


def _nonempty(x):
    return all(int(n)>0 for n in x.shape)


def _operand_meta(base, view, step, side):
    m = view.meta
    # The Wgrad left dY and right A follow the SFT GEMM coordinates; any
    # physical source metadata is kept separately from those logical axes.
    return dict(base,step=step,role=m['role'],path=m['path'],key=m['key'],
                shape=list(view.data.shape),source_shape=m['shape'],source_key=m['key'],
                source_consumer_role=m['consumer_role'],source_call_id=m['call_id'],
                source_record_index=m['record_index'],native_forward_reuse=view.fallback,
                consumer_op=m['consumer_op'],identity_evidence=m['identity_evidence'],
                parameter_layout=m['parameter_layout'],side=side,boundary='operand',
                quant_axis=1 if side=='left' else 0, tensor_scale_scope='local_dense_or_single_expert_gemm')


class Measurements:
    """Choose the statistics backend once per worker scope."""
    def __init__(self, opts, backend):
        args = {k:opts[k] for k in ('chunk_size','sample_size','seed')}
        self.chunk_size = opts['chunk_size']
        self.on_progress = opts.get('progress')
        self.temporal = None
        if opts.get('stats_device','cpu') == 'cuda':
            from pq_gpu_raw import raw_stats as device_raw
            from pq_gpu_pair import sft_pair_stats as device_pair
            from pq_gpu_temporal import GpuTemporalStorage
            self.raw = partial(device_raw,device=backend.device,**args)
            self.pair = partial(device_pair,device=backend.device,**args)
            self.temporal = GpuTemporalStorage(backend.device,opts.get('gpu_temporal_mib',512)*2**20,self.chunk_size)
        else:
            self.raw = partial(raw_stats,**args)
            self.pair = partial(sft_pair_stats,**args)

    def mark(self, phase, meta, scheme=None):
        if self.on_progress is not None:
            self.on_progress(phase,step=meta.get('step'),scheme=scheme,role=meta.get('role'),
                             expert=meta.get('expert'),direction=meta.get('direction'))


def _add_raw(emit, base, run, part, val, config):
    meta = dict(base,run=run,kind='raw',quant_part=part,dtype=_dtype(val),
                name=f"{base['direction']}/{base['role']}/{base['boundary']}/{part}",
                representation=f"{base['boundary']}_{part}")
    config.mark('raw', meta, run)
    stats = config.raw(val)
    config.mark('write', meta, run)
    emit(meta,stats)


def _add_pair(emit, base, scheme, part, ref, val, config, reference_dtype=None):
    meta = dict(base,run=scheme,reference_run='bf16',kind='pair',quant_part=part,
                dtype=f'{reference_dtype or _dtype(ref)}/{_dtype(val)}',
                name=f"{base['direction']}/{base['role']}/{base['boundary']}/{part}",
                representation=f"{base['boundary']}_{part}",alignment='共同 BF16 捕获、同一坐标')
    config.mark('pair', meta, scheme)
    stats = config.pair(ref,val)
    config.mark('write', meta, scheme)
    emit(meta,stats)


class Temporal:
    """Online FP64 sums for one format, expert and direction, never across scopes."""
    def __init__(self, work, config, steps, policy, emit, issues, scheme):
        self.work = work
        self.cfg = config
        self.steps = sorted(steps)
        self.policy = policy
        self.emit = emit
        self.issues = issues
        self.scheme = scheme
        self.series = {}
        self.stack = ExitStack()

    def __enter__(self):
        self.folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=self.work)))
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc is None:
                self.finish()
        finally:
            self.series.clear()
            self.stack.close()

    def add(self, meta, part, ref, val):
        self.cfg.mark('temporal', meta, self.scheme)
        coord, basis = temporal_coordinate_key(meta,meta,self.policy)
        if coord is None or not _nonempty(ref):
            self.issues.append(dict(meta,run=self.scheme,quant_part=part,severity='info',status='temporal_excluded',
                                    reason=basis if coord is None else '空张量没有有效坐标'))
            return
        ident = digest(self.scheme,meta['rank'],meta['layer'],meta['component'],meta['expert'],
                       meta['microbatch'],meta['direction'],meta['role'],meta['boundary'],part,meta.get('side'),coord)
        if ident not in self.series:
            shape = tuple(ref.shape)
            if self.cfg.temporal is None:
                sref = _open_accumulator(self.stack,self.folder/(ident+'-ref.npy'),shape)
                sdelta = _open_accumulator(self.stack,self.folder/(ident+'-delta.npy'),shape)
                sref.fill(0)
                sdelta.fill(0)
            else:
                sref,sdelta = self.cfg.temporal.allocate(self.stack,self.folder/ident,shape)
            self.series[ident] = (sref,sdelta,[],[])
        sref, sd, seen, rows = self.series[ident]
        step = meta['step']
        if seen and step <= seen[-1]:
            raise ValueError('同一位置的采集步重复或乱序')
        if self.cfg.temporal is None:
            summary = _update(ref,val,sref.reshape(-1),sd.reshape(-1),self.cfg.chunk_size)
        else:
            summary = self.cfg.temporal.update(ref,val,sref,sd)
        seen.append(step)
        dims = dict(meta,kind='temporal',run=self.scheme,reference_run='bf16',dtype='float64',
                    quant_part=part,temporal_series=ident,temporal_positions=self.policy,
                    temporal_alignment=basis,sampled_steps=seen.copy(),expected_steps=self.steps,
                    name=f"{meta['direction']}/{meta['role']}/逐坐标累计",
                    representation='fp64_coordinate_sum',latest_file=None)
        rows.append((dims,summary.metrics(math.prod(sd.shape),len(seen))))

    def finish(self):
        for _,sd,steps,rows in self.series.values():
            missing = sorted(set(self.steps)-set(steps))
            if missing:
                last = rows[-1][0]
                self.issues.append(dict(last,severity='info',status='temporal_partial',
                    missing_steps=missing,reason='此坐标序列只在列出的采样步得到有效配对；缺步未补零'))
            for idx,(meta,metrics) in enumerate(rows):
                charts = {}
                meta.update(missing_steps=missing,latest_step=steps[-1],
                            coverage_status='partial' if missing else 'complete')
                metrics['temporal_missing_expected_total'] = len(missing)
                if idx+1==len(rows):
                    self.cfg.mark('temporal_profile',meta,self.scheme)
                    profile = self.cfg.raw(sd)
                    metrics.update(profile['metrics'])
                    charts = profile['charts']
                    meta['temporal_profile']='sum'
                self.cfg.mark('write',meta,self.scheme)
                self.emit(meta,dict(metrics=metrics,charts=charts))


def _native_output(output, x):
    return x.T if output=='dW' else x


def _reference_step(g, base, step, output, operand_stats, emit, cfg, backend, cache_bytes):
    if operand_stats:
        for side,v in (('left',g.left),('right',g.right)):
            meta = _operand_meta(base,v,step,side)
            _add_raw(emit,meta,'bf16','reference',v.data,cfg)
    cfg.mark('gemm',g.output,'bf16')
    ref = None
    if cfg.temporal is not None:
        ref = backend.try_resident_reference(g.left.data,g.right.data,cache_bytes=cache_bytes)
    if ref is None:
        ref = backend.reference_gemm(g.left.data,g.right.data)
    ref = _native_output(output,ref)
    _add_raw(emit,{**g.output,'boundary':'raw_gemm'},'bf16','reference',ref,cfg)
    if _nonempty(ref):
        _add_raw(emit,{**g.output,'boundary':'applied_bf16'},'bf16','reference',backend.applied_output(ref),cfg)
    return ref


def _parts(view, side, scheme, backend=formats):
    return backend.parts(view.data,scheme,1 if side=='left' else 0,is_dy=view.meta['role']=='dY')


def _inspect_operand(view, side, part_pair, meta_base, scheme, step, cfg, emit, track, source=None):
    main, residual = part_pair
    reference = view.data if source is None else source
    native_dtype = _dtype(view.data)
    meta = _operand_meta(meta_base, view, step, side)
    _add_raw(emit,meta,scheme,'main',main,cfg)
    _add_pair(emit,meta,scheme,'main',reference,main,cfg,native_dtype)
    selected, part = main, 'main'
    if residual is not None:
        _add_raw(emit,meta,scheme,'residual',residual,cfg)
        selected, part = main+residual, 'effective'
        _add_raw(emit,meta,scheme,part,selected,cfg)
        _add_pair(emit,meta,scheme,part,reference,selected,cfg,native_dtype)
    track.add(meta,part,reference,selected)


def _evaluate_step(g, step, output, base, scheme, cfg, operands, emit, track, backend=formats):
    ref = g.raw_reference
    cfg.mark('gemm',g.output,scheme)
    resident = None
    if cfg.temporal is not None and _nonempty(g.left.data) and _nonempty(g.right.data):
        resident = backend.try_resident_step(g.left.data,g.right.data,scheme,lhs_is_dy=g.left.meta['role']=='dY')
    if not _nonempty(g.left.data) or not _nonempty(g.right.data):
        # This is the stored zero-token expert. With K=0 the FP32 GEMM gives
        # identical zero dW on every parameter slot for each of the schemes.
        for side,view in (('left',g.left),('right',g.right)):
            if operands and _nonempty(view.data):
                q = _parts(view,side,scheme,backend)
                _inspect_operand(view,side,q,base,scheme,step,cfg,emit,track)
        val = ref
    elif resident is not None:
        source_left,source_right,left,right,result = resident
        val = _native_output(output,result)
        if operands:
            _inspect_operand(g.left,'left',left,base,scheme,step,cfg,emit,track,source_left)
            _inspect_operand(g.right,'right',right,base,scheme,step,cfg,emit,track,source_right)
        del resident,source_left,source_right,left,right,result
    elif not operands and backend is not formats:
        result = backend.quantized_gemm(g.left.data,g.right.data,scheme,lhs_is_dy=g.left.meta['role']=='dY')
        val = _native_output(output,result)
    else:
        left = _parts(g.left,'left',scheme,backend)
        right = _parts(g.right,'right',scheme,backend)
        if operands:
            _inspect_operand(g.left,'left',left,base,scheme,step,cfg,emit,track)
            _inspect_operand(g.right,'right',right,base,scheme,step,cfg,emit,track)
        cfg.mark('gemm',g.output,scheme)
        val = _native_output(output,backend.matmul_parts(left,right))
        del left,right
    ometa = {**g.output,'boundary':'raw_gemm'}
    _add_raw(emit,ometa,scheme,'output',val,cfg)
    if _nonempty(val):
        _add_pair(emit,ometa,scheme,'output',ref,val,cfg)
        track.add(ometa,'output',ref,val)
        ameta = {**g.output,'boundary':'applied_bf16'}
        amain, aref = backend.applied_output(val), backend.applied_output(ref)
        _add_raw(emit,ameta,scheme,'output',amain,cfg)
        _add_pair(emit,ameta,scheme,'output',aref,amain,cfg)


def analyze_scope(files_by_step, scope, schemes, work, emit, opts):
    """Emit scalar/curve records. Missing tensors and verified-only exclusions are audited.

    One scope is (layer, rank, component). The incoming mapping contains one
    dictionary {W,A,dY: staged_pt_path} for every requested step, including
    empty dictionaries where the release is missing a member.
    """
    layer,rank,component = scope
    backend = formats
    if str(opts.get('device','cpu')).split(':')[0]=='cuda':
        from pq_cuda_engine import CudaBackend
        backend = CudaBackend(opts.get('profile','sft-v2'),opts.get('gpu_tile_mib',128),
                              device=opts['device'],carrier=opts.get('carrier','fp32'))
    cfg = Measurements(opts,backend)
    policy = opts.get('positions','verified')
    directions = opts.get('directions',tuple(REGIONS))
    if not set(directions).issubset(REGIONS) or policy not in ('verified','slots'):
        raise ValueError('未知回放方向或时间累计坐标约定')
    work = Path(work)
    work.mkdir(parents=True,exist_ok=True)
    issues = []
    cfg.mark('load',{})
    groups = _input_views(files_by_step,scope,issues)
    for (expert,micro),by_step in groups.items():
        for output in directions:
            print(f'回放 layer={layer} rank={rank} component={component} expert={expert} '
                  f'microbatch={micro} direction={output} steps={sorted(by_step)}',flush=True)
            dims = dict(layer=layer,rank=rank,component=component,expert=expert,microbatch=micro,
                        direction=REGIONS[output],phase='forward' if output=='Y' else 'backward',
                        consumer_role=USAGE[output],schema_version=2)
            by_time = {}
            ref_cache_left = 512 * 2**20
            for step,slots in sorted(by_step.items()):
                g = _build(step,slots,output,dims,issues)
                if g is None:
                    continue
                try:
                    g.raw_reference = _reference_step(g,dims,step,output,opts.get('operand_stats',True),
                                                      emit,cfg,backend,ref_cache_left)
                    if getattr(g.raw_reference,'is_cuda',False):
                        ref_cache_left -= g.raw_reference.numel()*g.raw_reference.element_size()
                except (ValueError,FloatingPointError) as err:
                    issues.append(dict(dims,step=step,role=output,severity='error',status='reference_error',reason=str(err)))
                    continue
                by_time[step] = g
            for scheme in schemes:
                with Temporal(work,cfg,opts.get('steps',files_by_step),policy,emit,issues,scheme) as track:
                    for step,g in by_time.items():
                        try:
                            _evaluate_step(g,step,output,dims,scheme,cfg,opts.get('operand_stats',True),emit,track,backend)
                        except (ValueError,FloatingPointError) as err:
                            issues.append(dict(dims,step=step,role=output,run=scheme,severity='error',
                                               status='numeric_error',reason=str(err)))
            for g in by_time.values():
                g.raw_reference = None
    if not groups:
        issues.append(dict(layer=layer,rank=rank,component=component,severity='error',status='empty_scope',
                           reason='此位置没有可用的 BF16 操作数'))
    return issues
