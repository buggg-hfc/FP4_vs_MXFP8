"""Sample a synthetic tensor from an exported empirical one-element distribution."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def _indices(text):
    if text is None:
        return None
    values = set()
    for part in text.split(','):
        match = re.fullmatch(r'\s*(\d+)(?:\s*-\s*(\d+))?\s*', part)
        if match is None:
            raise ValueError(f'Invalid index selection {part!r}. Use 0,2-4,7.')
        lo, hi = int(match[1]), int(match[2] or match[1])
        if hi < lo:
            raise ValueError(f'Descending range {part!r}.')
        values.update(range(lo, hi + 1))
    return values


def _read_input(path):
    path = Path(path)
    if path.is_dir():
        json_path = path / 'distribution_profiles.json'
        path = json_path if json_path.is_file() else path / 'review.zip'
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.split('/')[-1] == 'distribution_profiles.json']
            if len(names) != 1:
                raise ValueError('Expected one distribution_profiles.json in review.zip. Run the updated analyzer first.')
            with z.open(names[0]) as stream:
                return json.load(stream)
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def _select(args):
    source = _read_input(args.input)
    if source['format'] == 'dsv-distribution-v1':
        if any(v is not None for v in (args.roles, args.steps, args.ranks, args.layers, args.key, args.key_regex)):
            raise ValueError('A browser export is already pooled. Change filters in the report or use review.zip as --input.')
        return source
    if source['format'] != 'dsv-profiles-v1':
        raise ValueError('Expected a selected distribution JSON, distribution_profiles.json, analysis folder, or review.zip.')
    from pooled_distribution import pool_records, select_records
    roles = None if args.roles is None else {v.strip() for v in args.roles.split(',')}
    if roles is not None and (not roles or roles - {'A', 'dA'}):
        raise ValueError('Roles must be A or dA (or both, comma-separated).')
    key = args.key_regex if args.key is None else '^' + re.escape(args.key) + '$'
    if key is not None:
        re.compile(key)
    rows = list(select_records(source['records'], roles=roles, steps=_indices(args.steps),
                               ranks=_indices(args.ranks), layers=_indices(args.layers), key=key))
    if not rows:
        raise ValueError('No tensors matched the supplied filters.')
    pooled = pool_records(rows)
    selection = {'tensor_count': len(rows), 'tensor_ids': [r['meta'].get('id') for r in rows]}
    for field in ('role', 'step', 'rank', 'layer', 'key', 'dtype'):
        selection[field + 's'] = sorted({r['meta'][field] for r in rows if r['meta'].get(field) is not None})
    pooled['selection'] = selection
    return pooled


def _count(value):
    if type(value) is not int or not 0 <= value <= np.iinfo(np.int64).max:
        raise ValueError(f'Invalid element count {value!r}.')
    return value


def _profile_inputs(selected, nonfinite):
    profile, summary = selected['profile'], selected['summary']
    if profile.get('mode') not in ('exact', 'approx'):
        raise ValueError(f"Invalid profile mode {profile.get('mode')!r}.")
    values = np.asarray(profile['values'], dtype=np.float64)
    counts = [_count(v) for v in profile['counts']]
    if (values.ndim != 1 or values.size != len(counts) or not np.isfinite(values).all() or
            np.any(values[1:] < values[:-1])):
        raise ValueError('The profile requires sorted finite values and a matching list of integer counts.')
    if sum(counts) != _count(summary['n_finite']):
        raise ValueError('Profile multiplicities and the reported finite count disagree.')
    specials = [_count(summary.get(k, 0)) for k in ('n_nan', 'n_posinf', 'n_neginf')]
    if nonfinite == 'preserve':
        values = np.concatenate((values, [np.nan, np.inf, -np.inf]))
        counts.extend(specials)
    if not 0 < sum(counts) <= np.iinfo(np.int64).max:
        raise ValueError('Selected reference has no eligible elements or exceeds the supported int64 count.')
    return values, np.array(counts, dtype=np.int64)


def _draw_counts(weights, total_out, rng, method):
    total_in = int(weights.sum())
    if total_out == 0:
        return np.zeros_like(weights)
    if method == 'iid':
        # Omit zero-mass codes, including zero-probability nonfinite classes.
        ids = np.flatnonzero(weights)
        out = np.zeros_like(weights)
        out[ids] = rng.multinomial(total_out, weights[ids].astype(np.float64) / total_in)
        return out
    # Randomly shifted systematic resampling in integer arithmetic. Every
    # multiplicity is either floor or ceil of its ideal count. Same-sized
    # outputs retain every multiplicity, including the rarest extremes.
    shift = int(rng.integers(total_in))
    previous = cumulative = 0
    result = np.empty_like(weights)
    for i, weight in enumerate(weights):
        cumulative += int(weight)
        position = (cumulative * total_out + shift) // total_in
        result[i] = position - previous
        previous = position
    return result


def _describe(values, counts, source_rms=None):
    mask = counts > 0
    values, counts = values[mask], counts[mask]
    finite = np.isfinite(values)
    n = int(counts[finite].sum())
    metrics = {'n_total': int(counts.sum()), 'n_finite': n,
               'n_nan': int(counts[np.isnan(values)].sum()), 'n_posinf': int(counts[np.isposinf(values)].sum()),
               'n_neginf': int(counts[np.isneginf(values)].sum()), 'n_zero': int(counts[values == 0].sum())}
    names = ('min', 'max', 'mean', 'std', 'rms', 'zero_rate', 'abs_p99', 'abs_p999', 'abs_p9999',
             'rate_gt_source_6rms', 'energy_gt_source_6rms', 'energy_top_0p1pct')
    if not n:
        return {**metrics, **dict.fromkeys(names)}
    x, w = values[finite], counts[finite]
    magn = np.abs(x)
    peak = float(magn.max())
    unit = x / peak if peak else np.zeros_like(x)
    freq = w.astype(np.float64) / n
    e = np.square(unit)
    mean_unit = float(np.clip(np.dot(unit, freq), -1, 1))
    std = peak * math.sqrt(min(1., float(np.dot((unit - mean_unit)**2, freq))))
    mean = peak * mean_unit
    norm = min(1., float(np.dot(e, freq)))
    rms = peak * math.sqrt(norm)
    source_rms = rms if source_rms is None else source_rms
    if peak and 0 <= source_rms < peak:
        tail = np.abs(unit) > (source_rms / peak) * 6.
    else:
        tail = np.zeros(len(x), dtype=bool)
    metrics.update(min=float(x.min()), max=float(x.max()), mean=mean, std=std, rms=rms,
                   zero_rate=metrics['n_zero'] / n, rate_gt_source_6rms=int(w[tail].sum()) / n,
                   energy_gt_source_6rms=float(np.dot(e[tail], freq[tail]) / norm) if norm else None)
    order = np.argsort(magn)
    aw, ax, ae = w[order], magn[order], e[order]
    cumulative = np.cumsum(aw, dtype=np.int64)
    for name, den in [('abs_p99', 100), ('abs_p999', 1000), ('abs_p9999', 10000)]:
        j = np.searchsorted(cumulative, n - n // den, side='left')
        metrics[name] = float(ax[j])
    top = (n + 999) // 1000
    j = int(np.searchsorted(cumulative, n - top + 1, side='left'))
    cutoff_count = int(cumulative[j]) - (n - top)
    captured = float(np.dot(ae[j+1:], aw[j+1:].astype(np.float64))) + ae[j] * cutoff_count
    metrics['energy_top_0p1pct'] = min(1., float((captured / n) / norm)) if norm else None
    return metrics


def _cdf_gap(x, nx, y, ny):
    """Maximum absolute difference of the finite, signed, normalized CDFs."""
    a, b = np.isfinite(x) & (nx > 0), np.isfinite(y) & (ny > 0)
    if not np.any(a) or not np.any(b):
        return None
    points = np.union1d(x[a], y[b])
    cdfs = []
    for values, weights in ((x[a], nx[a]), (y[b], ny[b])):
        bins = np.zeros(len(points), dtype=np.int64)
        np.add.at(bins, np.searchsorted(points, values), weights)
        cdfs.append(np.cumsum(bins) / int(weights.sum()))
    return float(np.max(np.abs(cdfs[0] - cdfs[1])))


def _codebook(values, dtype):
    """Return shuffle-ready storage and the corresponding numeric representatives."""
    if dtype == 'bf16':
        import torch
        cast = torch.from_numpy(values).to(torch.bfloat16)
        return cast.view(torch.uint16).numpy(), cast.float().numpy().astype(np.float64)
    kind = {'fp16': np.float16, 'fp32': np.float32, 'fp64': np.float64}[dtype]
    with np.errstate(over='ignore'):
        stored = values.astype(kind)
    return stored, stored.astype(np.float64)


def _write_tensor(path, data, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.dsv-sim-', delete=False) as stream:
            tmp_path = Path(stream.name)
            if path.suffix.lower() == '.pt':
                import torch
                tensor = torch.from_numpy(data)
                if dtype == 'bf16':
                    tensor = tensor.view(torch.bfloat16)
                torch.save(tensor, stream)
            else:
                if dtype == 'bf16':
                    # Standard NumPy does not support bfloat16. Widen its exact bits
                    # to float32 for interoperable np.load(), including signed zero.
                    data = (data.astype(np.uint32) << 16).view(np.float32)
                np.save(stream, data, allow_pickle=False)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def generate(args):
    shape_parts = re.fullmatch(r'\s*\d+\s*(?:[,xX×]\s*\d+\s*)*', args.shape)
    if not shape_parts:
        raise ValueError('Shape must contain non-negative dimensions, e.g. 1,293,4,5120.')
    shape = tuple(int(s.strip()) for s in re.split(r'[,xX×]', args.shape))
    n_out = math.prod(shape)
    if n_out > np.iinfo(np.intp).max:
        raise ValueError('Requested tensor exceeds platform index capacity.')
    suffix = args.out.suffix.lower()
    if suffix not in {'.pt', '.npy'}:
        raise ValueError('--out must end with .pt or .npy.')
    selected = _select(args)
    values, weights = _profile_inputs(selected, args.nonfinite)
    rng = np.random.default_rng(args.seed)
    drawn = _draw_counts(weights, n_out, rng, args.method)
    codes, cast_values = _codebook(values, args.dtype)
    storage = np.repeat(codes, drawn)
    rng.shuffle(storage)
    source_summary = selected['summary']
    source_rms = source_summary.get('rms')
    reference = _describe(values, weights, source_rms)
    if source_rms is None:
        source_rms = reference['rms']
    generated = _describe(cast_values, drawn, source_rms)
    differences = {k: generated[k] - reference[k] for k in
                   ('zero_rate', 'rate_gt_source_6rms', 'energy_gt_source_6rms', 'energy_top_0p1pct')
                   if generated[k] is not None and reference[k] is not None}
    differences['max_finite_cdf_gap'] = _cdf_gap(values, weights, cast_values, drawn)
    path = args.out
    fit = path.with_suffix('.fit.json')
    if args.input.resolve() in (path.resolve(), fit.resolve()):
        raise ValueError('Input and output destinations overlap.')
    _write_tensor(path, storage.reshape(shape), args.dtype)
    storage_dtype = 'float32 (exact BF16 values)' if suffix == '.npy' and args.dtype == 'bf16' else args.dtype
    report = {'format': 'dsv-simulation-fit-v1', 'tensor_file': path.name, 'selection': selected.get('selection', {}),
              'source_profile_mode': selected['profile']['mode'], 'shape': shape, 'dtype': args.dtype, 'file_dtype': storage_dtype,
              'seed': args.seed, 'method': args.method, 'nonfinite_policy': args.nonfinite, 'threshold_source_rms': source_rms,
              'source_observed': {k: source_summary[k] for k in ('n_total', 'n_finite', 'n_nan', 'n_posinf', 'n_neginf',
                        'n_zero', 'min', 'max', 'mean', 'std', 'rms') if k in source_summary},
              'sampling_reference': reference, 'generated_after_cast': generated, 'fraction_differences': differences,
              'scope': 'One-element marginal, shuffled independently of original channel, token, tensor and A/dA pair. '
                       'An approx profile samples weighted representatives. RMS tail metrics use one shared source RMS.'}
    tmp_fit = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=fit.parent, encoding='utf-8', prefix='.dsv-fit-', delete=False) as f:
            tmp_fit = Path(f.name)
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp_fit, fit)
    finally:
        if tmp_fit is not None:
            tmp_fit.unlink(missing_ok=True)
    return path, fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='Selected distribution JSON, analyzer folder, profiles JSON, or review.zip')
    p.add_argument('--out', type=Path, required=True, help='Output .pt tensor or .npy array')
    p.add_argument('--roles', help='For unpooled input only, A,dA or one role')
    for name in ('steps', 'ranks', 'layers'):
        p.add_argument('--' + name, help='For unpooled input only, e.g. 0,2-7')
    keys = p.add_mutually_exclusive_group()
    keys.add_argument('--key', help='Exact original tensor key (empty string for a standalone tensor)')
    keys.add_argument('--key-regex', help='Regular expression matched against the original tensor key')
    p.add_argument('--method', choices=['stratified', 'iid'], default='stratified')
    p.add_argument('--nonfinite', choices=['preserve', 'exclude'], default='preserve')
    p.add_argument('--dtype', choices=['bf16', 'fp16', 'fp32', 'fp64'], default='bf16')
    p.add_argument('--shape', default='1,293,4,5120', help='Output dimensions, comma or x separated')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    try:
        path, fit = generate(args)
    except (ValueError, TypeError, OverflowError, KeyError, ImportError, OSError, re.error, zipfile.BadZipFile) as exc:
        p.exit(2, f'Cannot generate tensor: {exc}\n')
    print('Tensor:', path.resolve())
    print('Distribution fit:', fit.resolve())


if __name__ == '__main__':
    main()
