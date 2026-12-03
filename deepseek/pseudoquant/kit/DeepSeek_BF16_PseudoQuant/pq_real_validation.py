"""Real captured BF16 parity gate. Only bounded, correlated crops enter the CPU/CUDA check."""
from __future__ import annotations

import numpy as np


# Odd lengths retain full groups and exercise the terminal partial group.
_CROP_TIO = (67, 69, 71)
_SKINNY_MAX_TOKENS = 32768
_OUTPUTS = ('Y', 'dX', 'dW')


class _Unsuitable(ValueError):
    """This capture cannot exercise an aligned nonempty probe."""


def _dims(tio, output):
    t, i, o = tio
    return {'Y': (t, i, o), 'dX': (t, o, i), 'dW': (o, t, i)}[output]


def _choose_shapes(by_step, steps, origin):
    from deepseek_numeric.temporal import temporal_coordinate_key
    from pq_engine import REGIONS, USAGE, _build

    missing = [s for s in steps if s not in by_step]
    if missing:
        raise _Unsuitable(f'缺少同一 expert/microbatch 的采样步 {missing}')
    full = {}
    operands = {}
    coord = None
    for step in steps:
        directions = {}
        for output in _OUTPUTS:
            issues = []
            base = dict(origin, schema_version=2, direction=REGIONS[output],
                        phase='forward' if output == 'Y' else 'backward', consumer_role=USAGE[output])
            op = _build(step, by_step[step], output, base, issues)
            if op is None:
                why = issues[-1]['reason'] if issues else '操作数不完整'
                raise _Unsuitable(f'step={step}/{output}: {why}')
            directions[output] = op

        fwd = directions['Y']
        tio = (int(fwd.left.data.shape[0]), int(fwd.left.data.shape[1]), int(fwd.right.data.shape[1]))
        if min(tio) < 1:
            raise _Unsuitable(f'step={step} 空张量 T/I/O={tio}')
        if full and next(iter(full.values()))[1:] != tio[1:]:
            raise _Unsuitable(f'step={step} 前向参数特征维发生变化')
        for output, op in directions.items():
            m, k, n = _dims(tio, output)
            if tuple(op.left.data.shape) != (m,k) or tuple(op.right.data.shape) != (k,n):
                raise _Unsuitable(f'step={step}/{output} 与共同的 T/I/O={tio} 不匹配')
        grad = directions['dW'].output
        key, why = temporal_coordinate_key(grad, grad)
        if key is None or (coord is not None and key != coord):
            raise _Unsuitable(f'step={step} dW 跨步参数位置或布局未对齐 ({why})')
        coord = key
        full[step] = tio
        operands[step] = directions
    return operands, full


def _crop_lengths(full):
    return tuple(min(cap, *(shape[axis] for shape in full.values()))
                 for axis, cap in enumerate(_CROP_TIO))


def _sample_starts(full, sizes):
    limits = [min(v[axis] for v in full.values()) - size for axis, size in enumerate(sizes)]
    # Choose the same physical feature coordinates at every capture step. A 64-aligned
    # start preserves the block origins of all four formats on each contraction axis.
    candidates = [tuple((int(limit * fraction) // 64) * 64 for limit in limits)
                  for fraction in (0, 0.5, 1)]
    return list(dict.fromkeys(candidates))


def _crop(op, output, start, sizes):
    import torch

    m0, k0, n0 = _dims(start, output)
    m, k, n = _dims(sizes, output)
    lhs = op.left.data[m0:m0+m, k0:k0+k].detach().clone(memory_format=torch.contiguous_format)
    rhs = op.right.data[k0:k0+k, n0:n0+n].detach().clone(memory_format=torch.contiguous_format)
    return lhs, rhs


def _operand_info(array):
    x = array.float()
    count = x.numel()
    finite = int(x.isfinite().sum().item())
    nonzero = int(x.count_nonzero().item())
    if finite != count or nonzero == 0:
        raise _Unsuitable(f'裁剪操作数缺少有效信号：有限 {finite}/{count}, 非零 {nonzero}')
    return {'shape': list(x.shape), 'numel': count, 'finite': finite, 'nonzero': nonzero,
            'min': float(x.min()), 'max': float(x.max()), 'rms': float(x.double().square().mean().sqrt())}


def _example(ops, full, steps, start, sizes):
    inputs = {}
    sources = []
    varying = False
    for step in steps:
        inputs[step] = {}
        for output in _OUTPUTS:
            op = ops[step][output]
            pair = _crop(op, output, start, sizes)
            left, right = map(_operand_info, pair)
            varying |= (left['min'] != left['max'] or right['min'] != right['max'])
            original_k = _dims(full[step], output)[1]
            crop_k = int(pair[0].shape[1])
            sources.append(dict(step=step, output=output,
                                lhs_role=op.left.meta['role'], rhs_role=op.right.meta['role'],
                                full_lhs=list(op.left.data.shape), full_rhs=list(op.right.data.shape),
                                lhs_start=list(_dims(start, output)[:2]), rhs_start=list(_dims(start, output)[1:]),
                                crop_lhs=left, crop_rhs=right, full_k=original_k,
                                crop_k=crop_k, kept_full_k=original_k == crop_k))
            inputs[step][output] = pair
    if not varying:
        raise _Unsuitable('裁剪后各操作数都只有一个取值')
    k = min(full[steps[0]][0], _SKINNY_MAX_TOKENS)
    skinny_start = (0, start[1], start[2])
    skinny_size = (k, min(7, sizes[1]), min(5, sizes[2]))
    skinny = _crop(ops[steps[0]]['dW'], 'dW', skinny_start, skinny_size)
    skinny_left, skinny_right = map(_operand_info, skinny)
    skinny_info = dict(step=steps[0], output='dW', full_k=full[steps[0]][0], crop_k=k,
                       kept_full_k=k == full[steps[0]][0], k_cap=_SKINNY_MAX_TOKENS,
                       start_TIO=list(skinny_start), crop_TIO=list(skinny_size),
                       crop_lhs=skinny_left, crop_rhs=skinny_right)
    return inputs, sources, skinny, skinny_info


def _real_candidates(staged, steps, rejected):
    from pq_engine import _input_views

    def priority(scope):
        l, r, c = scope
        return ('expert' in c, c != 'attn.wq_a', c, l, r)

    for scope in sorted(staged, key=priority):
        layer, rank, component = scope
        origin = dict(layer=layer, rank=rank, component=component)
        files = staged[scope]
        missing = {s: sorted({'W','A','dY'} - files.get(s, {}).keys()) for s in steps}
        if any(missing.values()):
            rejected.append(dict(**origin, reason='缺少 BF16 成员', missing={s:v for s,v in missing.items() if v}))
            continue
        issues = []
        slots = _input_views({s: files[s] for s in steps}, scope, issues)
        if not slots:
            rejected.append(dict(**origin, reason='无法读取操作数', details=issues[:4]))
            continue
        for expert, micro in sorted(slots, key=lambda pos: (pos[0] is not None, str(pos[0]), str(pos[1]))):
            identity = dict(origin, expert=expert, microbatch=micro)
            try:
                ops, full = _choose_shapes(slots[expert, micro], steps, identity)
            except _Unsuitable as exc:
                rejected.append(dict(**identity, reason=str(exc)))
                continue
            sizes = _crop_lengths(full)
            for start in _sample_starts(full, sizes):
                try:
                    inputs, sources, skinny, skinny_info = _example(ops, full, steps, start, sizes)
                except _Unsuitable as exc:
                    rejected.append(dict(**identity, start_TIO=list(start), reason=str(exc)))
                    continue
                yield identity, inputs, sources, skinny, skinny_info


def _array(t):
    return t.detach().cpu().double().numpy()


def _round_f32_to_bf16(values):
    """Independent RNE oracle for finite FP32 inputs, retaining signed zero."""
    x = np.asarray(values, dtype=np.float32)
    u = x.view(np.uint32)
    rounded = (u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def _applied(expected, actual, actual_raw, *, label, raw, bound, verify):
    # Independently round both endpoints on CPU. Monotonic RNE preserves this closed interval
    # including half-way ties; casting the endpoints to FP32 matches the raw output grid.
    ref = _array(raw)
    low = _round_f32_to_bf16(ref - bound).astype('float64')
    high = _round_f32_to_bf16(ref + bound).astype('float64')
    center = _array(expected)
    grid_bound = np.maximum(center-low, high-center)
    actual_np = _array(actual)
    if np.any((actual_np < low) | (actual_np > high)):
        raise AssertionError(f'{label}: CUDA BF16 超出该坐标的可舍入区间')
    verify.compare_parts(_round_f32_to_bf16(_array(actual_raw)), actual, label=label + '/independent_rne')
    result = verify.compare_arrays(expected, actual, label=label, abs_bound=grid_bound)
    result['bf16_mismatches'] = int(np.count_nonzero(center != actual_np))
    return result


def _one_gemm(lhs, rhs, output, tag, gpu, verify, stats_tensors=None):
    import pq_formats as fmt
    from pq_engine import _native_output

    orient = lambda tensor: _native_output(output, tensor)
    by_role = output != 'Y'
    ref = orient(fmt.reference_gemm(lhs,rhs))
    resident_ref = (gpu.try_resident_reference(lhs,rhs,cache_bytes=ref.numel()*4)
                    if stats_tensors is not None else None)
    gpu_ref = orient(resident_ref if resident_ref is not None else gpu.reference_gemm(lhs,rhs))
    if stats_tensors is not None:
        stats_tensors.update(reference=gpu_ref,schemes={})
    ref_rne, gpu_ref_rne = fmt.applied_output(ref), gpu.applied_output(gpu_ref)
    ref_bound = orient(verify.gemm_bound((lhs.float(),None), (rhs.float(),None)))
    entries = {}
    prefix = dict(reference=verify.compare_arrays(ref, gpu_ref, label=tag+'/bf16/raw', abs_bound=ref_bound,
                                                  rel_l2_limit=2e-5),
                  reference_applied=_applied(ref_rne, gpu_ref_rne, gpu_ref, label=tag+'/bf16/applied',
                                             raw=ref, bound=ref_bound, verify=verify), by_scheme=entries)
    if stats_tensors is not None:
        prefix['resident_reference'] = resident_ref is not None
    deltas = {}
    signal_l2 = float(np.linalg.norm(_array(ref)))
    for scheme in fmt.SCHEMES:
        label = f'{tag}/{scheme}'
        cpu_l = fmt.parts(lhs, scheme, 1, is_dy=by_role)
        cpu_r = fmt.parts(rhs, scheme, 0)
        gpu_parts, part_checks = [], {}
        for side, cpu, x, axis, is_dy in [('lhs', cpu_l, lhs, 1, by_role), ('rhs', cpu_r, rhs, 0, False)]:
            other = gpu.parts(x, scheme, axis, is_dy=is_dy)
            gpu_parts.append(other)
            for part, a, b in zip(('main','residual'), cpu, other, strict=True):
                if a is None and b is None:
                    continue
                if a is None or b is None:
                    raise AssertionError(label + '/' + side + ': residual presence mismatch')
                part_checks[f'{side}_{part}'] = verify.compare_parts(a, b, label=f'{label}/{side}/{part}')
        raw_logical = fmt.matmul_parts(cpu_l,cpu_r)
        budget = verify.gemm_bound(cpu_l,cpu_r)
        raw, bound = orient(raw_logical), orient(budget)
        bundle = (gpu.try_resident_step(lhs,rhs,scheme,lhs_is_dy=by_role)
                  if stats_tensors is not None else None)
        resident_checks = []
        if bundle is not None:
            resident_checks = verify.compare_resident_step(bundle,lhs,rhs,(cpu_l,cpu_r),raw_logical,
                                                           budget,gpu,label+'/resident')
        graw = orient(bundle[-1] if bundle is not None else gpu.matmul_parts(*gpu_parts))
        if stats_tensors is not None:
            stats_tensors['schemes'][scheme] = graw
        direct = orient(gpu.quantized_gemm(lhs, rhs, scheme, lhs_is_dy=by_role))
        delta = _array(raw) - _array(ref)
        gdelta = _array(graw) - _array(gpu_ref)
        delta_bound = bound + ref_bound
        result = dict(parts=part_checks,
                      raw=verify.compare_arrays(raw,graw,label=label+'/raw',abs_bound=bound,rel_l2_limit=2e-5),
                      direct_raw=verify.compare_arrays(raw,direct,label=label+'/direct_raw',abs_bound=bound,
                                                       rel_l2_limit=2e-5),
                      applied=_applied(fmt.applied_output(raw),gpu.applied_output(graw),graw,
                                       label=label+'/applied',raw=raw,bound=bound,verify=verify),
                      signed_error=verify.compare_arrays(delta,gdelta,label=label+'/signed_error',
                                                         abs_bound=delta_bound,signal_l2=signal_l2),
                      nonzero_signed_errors=int(np.count_nonzero(delta)))
        if stats_tensors is not None:
            result.update(resident_gemm=bundle is not None, resident_checks=resident_checks)
        entries[scheme] = result
        if output == 'dW':
            deltas[scheme] = (delta, gdelta, delta_bound)
    return prefix, deltas, signal_l2


def _evaluate(inputs, sources, skinny, skinny_info, steps, gpu, verify, stats_device=None):
    stats_tensors = {}
    results, accumulated, prefixes = [], {}, []
    signal_prefix = 0.0
    for step in steps:
        for output in _OUTPUTS:
            kwargs = {}
            if stats_device is not None and output == 'dW':
                stats_tensors[step] = {}
                kwargs['stats_tensors'] = stats_tensors[step]
            report, deltas, signal = _one_gemm(*inputs[step][output], output, f'step_{step}/{output}', gpu, verify, **kwargs)
            results.append(dict(step=step, output=output, **report))
            if output != 'dW':
                continue
            signal_prefix += signal
            for scheme, values in deltas.items():
                if scheme not in accumulated:
                    accumulated[scheme] = values
                else:
                    for total, increment in zip(accumulated[scheme], values, strict=True):
                        total += increment
                expected, actual, allowed = accumulated[scheme]
                label = f'step_{step}/dW/{scheme}/coordinate_sum'
                tensor = verify.compare_arrays(expected,actual,label=label,abs_bound=allowed,signal_l2=signal_prefix)
                cpu_stats, gpu_stats = verify.temporal_values(expected), verify.temporal_values(actual)
                stat_checks = {k: verify.compare_arrays(np.asarray(cpu_stats[k]), np.asarray(gpu_stats[k]),
                                                         label=label+'/'+k,abs_bound=float(np.max(allowed)))
                               for k in ('mean','min','max','rms','std')}
                prefixes.append(dict(step=step,scheme=scheme,samples=steps.index(step)+1,shape=list(expected.shape),
                                     cpu=cpu_stats,gpu=gpu_stats,tensor=tensor,stat_checks=stat_checks))
    if not any(s['nonzero_signed_errors'] for row in results if row['output']=='dW' for s in row['by_scheme'].values()):
        raise _Unsuitable('所有方案在该裁剪 dW 上的有符号误差都为零，无法检验非零累计')
    report, _, _ = _one_gemm(*skinny, 'dW', f"skinny/step_{steps[0]}/dW", gpu, verify)
    results = dict(operands=sources, gemms=results, temporal_dW=prefixes, skinny_dW={**skinny_info,**report})
    if stats_device is not None:
        from pq_verify_stats import capture_checks
        results['statistics_validation'] = capture_checks(inputs[steps[0]]['Y'][0], stats_tensors, stats_device)
    return results


def verify_staged(staged, steps, profile, gpu_id, gpu_tile_mib, carrier='fp32', stats_device='cpu'):
    """Run the real gate in its own logical-GPU worker. A numerical mismatch is fatal."""
    import torch
    import pq_formats as fmt
    from pq_cuda_engine import CudaBackend
    import verify_gpu as verify

    requested = sorted(set(steps))
    if not requested or not staged:
        raise ValueError('真实校验没有候选采样步或已暂存位置')
    if carrier != 'fp32':
        raise ValueError('CUDA 真实样本校验需要 --carrier fp32')
    if stats_device not in ('cpu','cuda'):
        raise ValueError('统计设备需要 cpu 或 cuda')
    fmt.set_profile(profile, carrier)
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = CudaBackend(profile=profile, carrier=carrier, tile_mib=gpu_tile_mib, device=f'cuda:{gpu_id}')
    rejected = []
    for location, inputs, sources, skinny, skinny_info in _real_candidates(staged, requested, rejected):
        try:
            with torch.no_grad():
                report = _evaluate(inputs, sources, skinny, skinny_info, requested, gpu, verify,
                                   f'cuda:{gpu_id}' if stats_device == 'cuda' else None)
        except _Unsuitable as exc:
            rejected.append(dict(**location,reason=str(exc)))
            continue
        except (AssertionError, RuntimeError, ValueError, FloatingPointError) as exc:
            raise RuntimeError(f'真实 BF16 数值校验失败：{location}，{exc}') from exc
        torch.cuda.synchronize(gpu_id)
        return dict(status='passed', scope=location, steps=requested, profile=profile, carrier=carrier,stats_device=stats_device,
                    gpu_id=gpu_id, device_name=torch.cuda.get_device_name(gpu_id),
                    schemes=list(fmt.SCHEMES), crop_limits_TIO=list(_CROP_TIO),
                    dy_tensor_scale='recomputed for each cropped dY operand on CPU and GPU',
                    accumulated_boundary='raw_gemm in saved dW [input,output] order; sum FP64 per coordinate',
                    skipped_candidate_count=len(rejected), skipped_candidates=rejected[:12], **report)
    descriptions = '; '.join(f"{r['component']} L{r['layer']}/r{r['rank']} "
                             f"expert={r.get('expert')} {r['reason']} {r.get('missing', '')}"
                             for r in rejected[:12])
    raise RuntimeError(f'无覆盖所有采样步 {requested} 的可用 BF16 真实探针。'
                       f'尝试位置/切片 {len(rejected)} 个。{descriptions}')
