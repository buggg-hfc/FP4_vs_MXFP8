"""Compare each selected CUDA replay device with the pinned CPU numerical recipe."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _array(value):
    import numpy as np
    if hasattr(value, 'detach'):
        value = value.detach().cpu().contiguous().numpy()
    return np.asarray(value)


def _l2(values):
    import numpy as np
    return float(np.linalg.norm(values.reshape(-1)))


def _relative(error, scale):
    # None represents an undefined relative error at a zero denominator.
    return error / scale if scale else (0.0 if not error else None)


def compare_arrays(expected, actual, *, label, abs_bound, rtol=0.0,
                   rel_l2_limit=None, signal_l2=None):
    """Reject nonfinite data, shape changes, or any element outside its error budget."""
    import numpy as np
    x, y = _array(expected).astype('float64'), _array(actual).astype('float64')
    if x.shape != y.shape or not x.size:
        raise AssertionError(f'{label}: incompatible/empty shapes {x.shape}, {y.shape}')
    budget = np.broadcast_to(np.asarray(abs_bound, dtype='float64'), x.shape) + rtol*np.abs(x)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(budget).all()
            and (budget >= 0).all()):
        raise AssertionError(f'{label}: nonfinite values or invalid comparison budget')
    difference = np.abs(y-x)
    delta_l2, expected_l2 = _l2(difference), _l2(x)
    rel = _relative(delta_l2, expected_l2)
    result = dict(label=label, elements=x.size, max_abs=float(difference.max()), relative_l2=rel,
                  max_allowed=float(budget.max()), excess_elements=int((difference > budget).sum()))
    if signal_l2 is not None:
        result['relative_to_signal_l2'] = _relative(delta_l2, float(signal_l2))
    l2_checked = False
    if rel_l2_limit is not None:
        # At a cancellation-dominated output, its own norm can be zero or
        # smaller than the propagated rounding uncertainty. The componentwise
        # budget remains binding there; a ratio to that output is ill-conditioned.
        l2_checked = expected_l2 > _l2(budget)
        result['relative_l2_limit'] = rel_l2_limit
        result['relative_l2_checked'] = l2_checked
    if result['excess_elements'] or (l2_checked and (rel is None or rel > rel_l2_limit)):
        index = np.unravel_index(np.argmax(difference-budget), x.shape)
        raise AssertionError(f'{label}: {result}; index={tuple(map(int,index))}, '
                             f'CPU={x[index]:.10g} device={y[index]:.10g} limit={budget[index]:.6g}')
    return result


def compare_parts(expected, actual, *, label):
    """Bitwise comparison of FP32 reconstructed values, including the sign of zero."""
    import numpy as np
    x, y = _array(expected), _array(actual)
    if x.dtype != np.float32 or y.dtype != np.float32 or x.shape != y.shape:
        raise AssertionError(f'{label}: different shape or invalid dtype {x.shape}/{x.dtype}, {y.shape}/{y.dtype}')
    wrong = x.view('uint32') != y.view('uint32')
    if np.any(wrong):
        ix = tuple(np.argwhere(wrong)[0])
        raise AssertionError(f'{label}: {int(wrong.sum())} different FP32 bit patterns, '
                             f'first={tuple(map(int,ix))} expected=0x{int(x.view("uint32")[ix]):08x} '
                             f'actual=0x{int(y.view("uint32")[ix]):08x}')
    if not np.isfinite(x).all():
        raise AssertionError(f'{label}: expected finite fixture')
    return dict(label=label, elements=x.size, bitwise_equal=True,
                negative_zero=int(((x == 0) & np.signbit(x)).sum()))


def gemm_bound(lhs_parts, rhs_parts):
    """Absolute budget per output coordinate for *two* FP32 GEMM evaluations.

    For a dot with k products and at most two final FP32 additions, gamma(k+2)
    bounds the error relative to the sum of the magnitudes of the exact products.
    CUDA and CPU may use different FP32 reduction orders. Test matrices are small.
    """
    import numpy as np
    a, ar = lhs_parts
    b, br = rhs_parts
    def magnitudes(x):
        return np.abs(_array(x).astype('float64'))
    a, b = magnitudes(a), magnitudes(b)
    scale = a @ b
    if ar is not None:
        scale += a @ magnitudes(br)
        scale += magnitudes(ar) @ b
    ku = (a.shape[1]+2)*2.0**-24
    if ku >= 1:
        raise ValueError('GEMM reduction too wide for this floating-point bound')
    return scale*(2*ku/(1-ku)) + np.finfo('float32').tiny


def temporal_values(x):
    """Population statistics of the FP64 coordinate-wise signed-error sum."""
    import numpy as np
    a = _array(x).astype('float64')
    return dict(mean=float(a.mean()), min=float(a.min()), max=float(a.max()),
                rms=float(np.sqrt(np.mean(a*a))), std=float(a.std()))


def _gpu_selection(spec, count):
    if count < 1:
        raise ValueError('PyTorch 未检测到可见 CUDA 设备')
    if spec is None or spec == 'all':
        return list(range(count))
    ids = [int(part.strip()) for part in spec.split(',')]
    if len(set(ids)) != len(ids) or any(not 0 <= i < count for i in ids):
        raise ValueError(f'GPU 编号需唯一且属于可见逻辑设备 0..{count-1}')
    return ids


def _goldens(device, backend):
    import numpy as np
    import torch
    from pq_cuda_formats import nv_scale, round_bf16
    checks = []
    x = np.array([0.,-0.,1+2**-8,-(1+2**-8),1+3*2**-8,-(1+3*2**-8),
                  2.**-134,-2.**-134,3*2.**-134,-3*2.**-134], dtype='float32')
    y = np.array([0.,-0.,1.,-1.,1+2**-6,-(1+2**-6),0.,-0.,2.**-132,-2.**-132],dtype='float32')
    checks.append(compare_parts(y, round_bf16(torch.from_numpy(x).to(device)), label='BF16 RNE/midpoints/subnormals'))
    # With an amax of 448 E8M0 is 1. Just above that boundary it is 2, so
    # the same smallest E4M3 subnormal now rounds to zero. Both 32-wide
    # groups and the trailing partial group use independent local scales.
    entries = [448.,432.,400.,1.0625,1.1875,-1.0625,-1.1875,2.**-10,-2.**-10,
               3*2.**-10,-3*2.**-10,2.**-9,-2.**-9,-0.]
    expected = [448.,448.,384.,1.,1.25,-1.,-1.25,0.,-0.,2.**-8,-2.**-8,
                2.**-9,-2.**-9,-0.]
    xs = np.zeros((1,67), dtype='float32')
    ys = xs.copy()
    xs[0,:len(entries)], ys[0,:len(entries)] = entries, expected
    xs[0,32:36], ys[0,32:36] = [450.,2.**-9,-2.**-9,-0.], [448.,0.,-0.,-0.]
    xs[0,-3:], ys[0,-3:] = [224.,2.**-10,-2.**-10], [224.,2.**-10,-2.**-10]
    for axis, src, want in [(1,xs,ys),(0,xs.T,ys.T)]:
        got, residual = backend.parts(torch.from_numpy(src), 'mxfp8_train', axis)
        if residual is not None:
            raise AssertionError('MXFP8 unexpectedly returned a residual part')
        checks.append(compare_parts(want, got, label=f'MXFP8 E4M3/E8M0 golden axis={axis}'))
    nvint_zero = 0.0 if backend.profile == 'h20-r2' else -0.0
    for scheme, inputs, want in (
        ('hif4_thr_3mm',[7.,.5,-.5,1.5],[7.,1.,-1.,2.]),
        ('nvint4_dy_ts_ue5m3_3mm',[7.,.5,-.5,1.5,-1.5,2.5],[7.,0.,nvint_zero,2.,-2.,2.]),
        ('nvfp4_dy_ts_ue5m3_3mm',[6.,.25,-.25,.75,1.25,1.75,2.5,3.5,5.],
         [6.,0.,-0.,1.,1.,2.,2.,4.,4.])):
        src = torch.from_numpy(np.array([inputs], dtype='float32'))
        main, _ = backend.parts(src,scheme,1)
        checks.append(compare_parts(np.array([want], dtype='float32'), main, label=scheme+' payload golden'))
    # Exact UE5M3 midpoints from rows 11 and 14 of the production fixture.
    nvint = 'nvint4_dy_ts_ue5m3_3mm'
    nvfp = 'nvfp4_dy_ts_ue5m3_3mm'
    peaks = np.array([[1.5859375, .21875, -.21875], [2.734375, .375, -.375]], dtype='float32')
    want = np.array([[1.53125, .21875, -.21875], [2.625, .375, -.375]], dtype='float32')
    main, _ = backend.parts(torch.from_numpy(peaks), nvint, 1)
    checks.append(compare_parts(want, main, label='NVINT4 group scale exact /7 halfway'))
    peak = torch.from_numpy(np.array([.52734375], dtype='float32')).to(device)
    for scheme, word in [(nvint, 0x35305398), (nvfp, 0x354db6db)]:
        want = np.array([word], dtype='uint32').view('float32')
        result = nv_scale(peak, scheme, backend.profile)
        if result.ndim != 0:
            raise AssertionError(scheme+' global dY scale must be a scalar')
        checks.append(compare_parts(want, result.reshape(1), label=scheme+' global dY scale exact divisor'))
    # In SFT v2 the second group's /6 follows dY normalization. H20 R2
    # normalizes the group scale after /6 and has its own expected result.
    sample = np.zeros((1,32), dtype='float32')
    sample[0,0], sample[0,16:19] = 1.421875, [.96484375, .25, -.5]
    want = np.zeros_like(sample)
    want[0,0] = sample[0,0]
    words = ([1063911425,1047134209,3203006465] if backend.profile == 'sft-v2'
             else [1065484288,1048707072,3204579328])
    want[0,16:19] = np.array(words, dtype='uint32').view('float32')
    main, _ = backend.parts(torch.from_numpy(sample), nvfp, 1, is_dy=True)
    checks.append(compare_parts(want, main, label='NVFP4 normalized group scale /6'))
    return checks


def _fixture(step):
    import numpy as np
    import torch
    # An exact sign reversal in step 2 makes the true error prefix zero.
    # Step 3 changes both inputs. dY spans many orders of magnitude so
    # per-stripe refitting of the NV dY tensor scale measurably changes codes.
    rng = np.random.default_rng(73219 if step < 3 else 29015)
    a, w, dy = (rng.normal(size=shape) for shape in ((15,69),(69,21),(15,21)))
    dy[:8] *= 2.**-22
    dy[:,:8] *= 2.**-20
    dy[-1,-1] = 29.25
    dy *= -1 if step == 2 else 1
    return tuple(torch.from_numpy(z.astype('float32')).to(torch.bfloat16).float() for z in (a,w,dy))


def _quant_reference(lhs, rhs, scheme, direction, profile):
    if profile == 'h20-r2':
        from pq_vendor.h20.gemm import quantized_gemm
        return quantized_gemm(lhs,rhs,scheme,direction=direction)
    from pq_vendor.sft.quant_linear import gemm
    return gemm(lhs,rhs,scheme,lhs_is_dy=direction!='fwd',backend='fp32_sim')


def compare_resident_step(bundle, lhs, rhs, expected_parts, expected_raw, bound, backend, label):
    """Check the actual in-device BF16 upload, reconstructed operands, raw GEMM and RNE."""
    from pq_formats import applied_output

    a, b, left, right, raw = bundle
    rows = [compare_parts(lhs.float(), a, label=label+'/source0'),
            compare_parts(rhs.float(), b, label=label+'/source1')]
    for side, (wanted, got) in enumerate(zip(expected_parts, (left, right), strict=True)):
        for part, (x,y) in enumerate(zip(wanted,got,strict=True)):
            key = f'{label}/operand{side}.{part}'
            if x is None and y is None:
                continue
            if x is None or y is None:
                raise AssertionError(key+' residual presence mismatch')
            rows.append(compare_parts(x,y,label=key))
    rows.append(compare_arrays(expected_raw, raw, label=label+'/raw', abs_bound=bound, rel_l2_limit=2e-5))
    rows.append(compare_parts(applied_output(raw.cpu()), backend.applied_output(raw), label=label+'/applied RNE'))
    return rows


def _fixed_resident_backend(profile, device):
    from pq_cuda_engine import CudaBackend

    class FixtureBackend(CudaBackend):
        def _can_reside(self, needed):
            # The production heuristic reserves 1/4 of device RAM. These fixed
            # matrices are under 256 KiB; an actual allocation failure still
            # aborts the gate. No captured data is run through this backend.
            return needed <= 256 * 1024

    return FixtureBackend(profile=profile,device=device,tile_bytes=4096)


def _protocol(full, tiled, device, profile, checks=None, *, resident=None):
    import numpy as np
    import torch
    from pq_formats import SCHEMES, applied_output, parts, reference_gemm, set_profile
    set_profile(profile,'fp32')
    checks = [] if checks is None else checks
    checks.extend(_goldens(device,full))
    sums = {}
    for step in (1,2,3):
        a, w, dy = _fixture(step)
        directions = [('fwd',a,w),('dgrad',dy,w.T),('wgrad',dy.T,a)] if step == 1 else [('wgrad',dy.T,a)]
        for direction, lhs, rhs in directions:
            is_dy = direction != 'fwd'
            reference = reference_gemm(lhs,rhs)
            ref_bound = gemm_bound((lhs,None),(rhs,None))
            ref_gpu = tiled.reference_gemm(lhs,rhs)
            label = f'{direction}/step={step}'
            checks.append(compare_arrays(reference,ref_gpu,label=label+'/bf16/ref',abs_bound=ref_bound,
                                         rel_l2_limit=2e-5))
            check_resident = resident is not None and step == 1
            if check_resident:
                stored_lhs, stored_rhs = lhs.to(torch.bfloat16), rhs.to(torch.bfloat16)
                resident_ref = resident.try_resident_reference(stored_lhs,stored_rhs,cache_bytes=reference.numel()*4)
                if resident_ref is None:
                    raise RuntimeError(label+' insufficient GPU memory for the small resident BF16 validation fixture')
                checks.append(compare_arrays(reference,resident_ref,label=label+'/resident/bf16/ref',
                                             abs_bound=ref_bound,rel_l2_limit=2e-5))
            for scheme in SCHEMES:
                name = scheme+'/'+label
                cpu_parts = (parts(lhs,scheme,1,is_dy=is_dy),parts(rhs,scheme,0))
                host_parts = {}
                if step == 1:
                    # Verify the fixture can distinguish a wrong per-row NV dY fit.
                    if is_dy and scheme in SCHEMES[2:]:
                        locally_fitted = parts(lhs[:1],scheme,1,is_dy=True)[0]
                        if np.array_equal(_array(cpu_parts[0][0][:1]),_array(locally_fitted)):
                            raise AssertionError(name+' NV fixture does not distinguish a local dY fit')
                modes = [('whole',full),('tile',tiled)] if step == 1 else [('tile',tiled)]
                for mode, backend in modes:
                    host_parts[mode] = []
                    for side,(operand,axis,flag,expected) in enumerate((
                            (lhs,1,is_dy,cpu_parts[0]), (rhs,0,False,cpu_parts[1]))):
                        actual = backend.parts(operand, scheme, axis, is_dy=flag)
                        host_parts[mode].append(actual)
                        for part,(x,y) in enumerate(zip(expected,actual)):
                            if x is None and y is None:
                                continue
                            if x is None or y is None:
                                raise AssertionError(name+' missing or unexpected reconstructed part')
                            checks.append(compare_parts(x,y,label=f'{name}/{mode}/operand{side}.{part}'))
                cpu = _quant_reference(lhs,rhs,scheme,direction,profile)
                bound = gemm_bound(*cpu_parts)
                if check_resident:
                    bundle = resident.try_resident_step(stored_lhs,stored_rhs,scheme,lhs_is_dy=is_dy)
                    if bundle is None:
                        raise RuntimeError(name+' insufficient GPU memory for the small resident quantization fixture')
                    checks.extend(compare_resident_step(bundle,stored_lhs,stored_rhs,cpu_parts,cpu,bound,
                                                        resident,name+'/resident'))
                raw = tiled.matmul_parts(*host_parts['tile'])
                checks.append(compare_arrays(cpu,raw,label=name+'/tiled GEMM',abs_bound=bound,rel_l2_limit=2e-5))
                direct = tiled.quantized_gemm(lhs,rhs,scheme,lhs_is_dy=is_dy)
                checks.append(compare_arrays(cpu,direct,label=name+'/direct tiled GEMM',abs_bound=bound,rel_l2_limit=2e-5))
                if step == 1:
                    full_raw = full.matmul_parts(*host_parts['whole'])
                    checks.append(compare_arrays(cpu,full_raw,label=name+'/whole GEMM',abs_bound=bound,rel_l2_limit=2e-5))
                    checks.append(compare_arrays(full_raw,raw,label=name+'/tile parity',abs_bound=bound,rel_l2_limit=2e-5))
                    checks.append(compare_parts(applied_output(raw),tiled.applied_output(raw),label=name+'/applied RNE'))
                if direction != 'wgrad':
                    continue
                # Capture's dW has [input_width, output_width] coordinates.
                delta_cpu = (_array(cpu).astype('float64')-_array(reference)).T
                delta_gpu = (_array(raw).astype('float64')-_array(ref_gpu)).T
                if scheme not in sums:
                    sums[scheme] = [np.zeros_like(delta_cpu) for _ in range(4)]
                xc, xg, limits, signal = sums[scheme]
                xc += delta_cpu
                xg += delta_gpu
                limits += (bound + ref_bound).T
                signal += np.abs(_array(reference).T)
                checks.append(compare_arrays(xc,xg,label=name+'/FP64 coordinate prefix',
                                             abs_bound=limits,signal_l2=_l2(signal)))
                cpu_stats, gpu_stats = temporal_values(xc), temporal_values(xg)
                # Mean, min, max, population std and RMS are all 1-Lipschitz
                # in the L-infinity norm on the coordinate-wise difference.
                for key in cpu_stats:
                    checks.append(compare_arrays(cpu_stats[key],gpu_stats[key],label=name+'/prefix '+key,
                                                 abs_bound=limits.max()))
                if step == 2 and (np.any(xc) or np.any(xg)):
                    raise AssertionError(name+' opposite signed deltas did not exactly cancel')
                if step in (1,3) and not np.any(xc):
                    raise AssertionError(name+' signed-error probe is unexpectedly degenerate')
    return checks


def _case_matrix(checks):
    rows = []
    for check in checks:
        label = check['label']
        if label.endswith('/step=1/tiled GEMM'):
            scheme, direction, *_ = label.split('/')
            rows.append(dict(scheme=scheme,direction=direction,max_abs=check['max_abs'],
                             relative_l2=check['relative_l2'],status='passed'))
    return rows


class DeviceMismatch(AssertionError):
    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


def _ieee_environment():
    # Do this before importing torch or creating the first cuBLAS handle.
    settings = ('NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')
    torch = sys.modules.get('torch')
    initialized = getattr(getattr(torch,'cuda',None),'is_initialized',lambda: False)
    if initialized() and any(os.environ.get(key)=='1' for key in settings):
        raise RuntimeError('TF32 override was enabled when CUDA initialized. Run verify_gpu.py as a fresh process.')
    for key in settings:
        os.environ[key] = '0'


def verify_device(device, *, profile='sft-v2', carrier='fp32', stats_device='cuda'):
    _ieee_environment()
    import torch
    from pq_cuda_engine import CudaBackend
    from pq_formats import numeric_manifest, set_profile
    if carrier != 'fp32':
        raise ValueError('CUDA 校验目前支持 --carrier fp32')
    if isinstance(device,int):
        index = device
    else:
        spec = torch.device(device)
        index = spec.index if spec.type == 'cuda' else None
    if index is None or not 0 <= index < torch.cuda.device_count():
        raise ValueError(f'需要可见的 cuda:N 设备，收到 {device}')
    torch.cuda.set_device(index)
    name = f'cuda:{index}'
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    set_profile(profile,carrier)
    numeric_manifest()
    result = dict(device=index,name=torch.cuda.get_device_name(index),
                  capability=list(torch.cuda.get_device_capability(index)),torch=str(torch.__version__),
                  cuda=str(torch.version.cuda),profile=profile,carrier=carrier)
    result['stats_device'] = stats_device
    checks = []
    try:
        with torch.inference_mode():
            whole = CudaBackend(profile=profile, carrier=carrier, device=name, tile_mib=64)
            tiled = CudaBackend(profile=profile, carrier=carrier, device=name, tile_bytes=4096)
            resident = _fixed_resident_backend(profile,name) if stats_device == 'cuda' else None
            _protocol(whole,tiled,name,profile,checks=checks,resident=resident)
            if stats_device == 'cuda':
                from pq_verify_stats import fixed_checks
                checks.extend(fixed_checks(name))
            elif stats_device != 'cpu':
                raise ValueError('统计设备需要 cpu 或 cuda')
            torch.cuda.synchronize(index)
    except Exception as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    else:
        result['status'] = 'passed'
    result.update(total_checks=len(checks),strict_operand_checks=sum('bitwise_equal' in r for r in checks),
                  scheme_directions=_case_matrix(checks),checks=checks)
    if result['status'] == 'failed':
        raise DeviceMismatch(result['error'],result)
    return result


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    tmp.replace(path)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpus',help='逗号分隔的可见 CUDA 逻辑编号，默认全部')
    cli.add_argument('--profile',default='sft-v2',choices=('sft-v2','h20-r2'))
    cli.add_argument('--carrier',default='fp32',choices=('fp32','bf16-round-fp32'))
    cli.add_argument('--stats-device', choices=('cpu','cuda'), default='cuda',
                     help='cuda 同时验收 GPU 标量、分箱、图表与逐坐标累计')
    cli.add_argument('--out',type=Path,help='逐项比对 JSON')
    args = cli.parse_args(argv)
    report = dict(status='failed',profile=args.profile,carrier=args.carrier,stats_device=args.stats_device,devices=[])
    try:
        _ieee_environment()
        import torch
        if args.carrier != 'fp32':
            raise ValueError('CUDA 校验目前支持 --carrier fp32')
        ids = _gpu_selection(args.gpus,torch.cuda.device_count())
        for device in ids:
            try:
                result = verify_device(device,profile=args.profile,carrier=args.carrier,stats_device=args.stats_device)
            except DeviceMismatch as exc:
                result = exc.result
            except Exception as exc:
                result = dict(status='failed',device=device,error=f'{type(exc).__name__}: {exc}')
            report['devices'].append(result)
            if result['status']=='passed':
                print(f'GPU {device} {result["name"]} PASS {result["total_checks"]} 项，'
                      f'其中 {result["strict_operand_checks"]} 项逐位校验。',flush=True)
            else:
                print(f'GPU {device} FAIL {result["error"]}',file=sys.stderr,flush=True)
        report['status'] = 'passed' if all(r['status']=='passed' for r in report['devices']) else 'failed'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        print(report['error'],file=sys.stderr,flush=True)
    if args.out:
        _write_json(args.out,report)
    return 0 if report['status']=='passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
