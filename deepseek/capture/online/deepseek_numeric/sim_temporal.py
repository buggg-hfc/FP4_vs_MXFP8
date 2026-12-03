"""Expose final signed error tensors to the same distribution fitter as raw records."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import numpy as np

from .rawstats import raw_stats
from .simulation import load_charts
from .temporal import _open_accumulator


def _final_rows(rows):
    # A prefix can point to the file containing the FINAL tensor. Choose the
    # actual last record before applying --steps or any other user filter.
    latest = {}
    for row in rows:
        if row.get('kind') != 'temporal':
            continue
        key = row.get('temporal_series') or row.get('latest_file') or row.get('id')
        step = row.get('step')
        if not key or not isinstance(step, int) or isinstance(step, bool):
            raise ValueError('Temporal record lacks a series identity or integer step')
        previous = latest.get(key)
        if previous is None or step > previous['step']:
            latest[key] = row
        elif step == previous['step'] and previous['id'] != row['id']:
            raise ValueError(f'Duplicate final temporal candidates for {key} at step {step}')
    for row in latest.values():
        if row.get('latest_step', row['step']) != row['step']:
            continue
        yield row


def _sources(report):
    report = Path(report).resolve()
    if (report / 'report' / 'records.jsonl').is_file():
        report = report / 'report'
    if (report / 'records.jsonl').is_file():
        # The analyzer writes tensor paths relative to its output directory,
        # one level above the report directory.
        with (report / 'records.jsonl').open(encoding='utf-8') as f:
            rows = (json.loads(line) for line in f if line.strip())
            for row in _final_rows(rows):
                yield report.parent, report, row
        return
    if (report / 'replay.json').is_file():
        replay = json.loads((report / 'replay.json').read_text(encoding='utf-8'))
        temporal = replay.get('temporal') or {}
        observed = temporal.get('matched_steps') or []
        if observed:
            final_step = max(observed)
            for row in replay.get('records', []):
                if row.get('kind') == 'temporal' and row.get('step') == final_step:
                    yield report, report, {**row, 'temporal_series': row.get('temporal_series') or row['id'],
                                   'latest_step': final_step, 'latest_file': temporal.get('sum_file'),
                                   'mean_file': temporal.get('mean_file'), 'sampled_steps': observed}
                    return
            raise ValueError('Replay final step has no corresponding temporal record')
        return
    raise ValueError(f'Temporal simulation needs a report containing records.jsonl or replay.json: {report}')


def iter_temporal_sources(report, args, matches=None):
    """Yield filtered final records with the metrics/charts expected by the simulator.

    The analyzer and GEMM replay both store FP64 sums, sometimes also means.
    Derive a missing mean in a temporary disk-backed array, using the number
    of matched observations for this series. Nonfinite coordinates stay excluded.
    """
    quantity = getattr(args, 'temporal_value', 'sum')
    if quantity not in ('mean', 'sum'):
        raise ValueError(f'Unknown temporal error statistic {quantity}')
    chunk = getattr(args, 'chunk_size', 262144)
    if chunk < 1:
        raise ValueError('chunk_size must be positive')
    for base, chart_root, row in _sources(report):
        if matches is not None and not matches(row):
            continue
        try:
            yield _profile(base, chart_root, row, args, quantity, chunk)
        except (OSError, ValueError, TypeError, ArithmeticError, EOFError) as exc:
            # The simulator records per-source issues and still fits good series.
            yield row, ValueError(str(exc))


def _profile(base, chart_root, row, args, quantity, chunk):
    summed = row.get('latest_file')
    mean = row.get('mean_file') if quantity == 'mean' else None
    rel = mean or summed
    steps = row.get('sampled_steps') or []
    count = (row.get('metrics') or {}).get('temporal_samples', len(steps))
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0 or (steps and count != len(steps)):
        raise ValueError(f"{row['id']}: inconsistent number of accumulated observations")
    if not rel:
        if row.get('temporal_profile') == 'sum':
            if quantity == 'mean' and count != 1:
                raise ValueError(f"{row['id']}: this statistics-only report holds the final sum distribution. "
                                 "Use --temporal-value sum; each generated FP32 sum can be divided by "
                                 f"the {count} observed steps to simulate the corresponding mean.")
            charts = load_charts(chart_root, row)
            return {**row, 'temporal_value': quantity, 'temporal_samples': count, 'latest_step': row['step'],
                    'temporal_source_file': row.get('chart_js')}, charts
        raise ValueError(f"{row['id']}: the selected series has no saved signed tensor or sum distribution")
    if Path(rel).is_absolute():
        raise ValueError(f'Expected a relative signed tensor path: {rel}')
    path = (base / rel).resolve()
    if not path.is_relative_to(base) or path.suffix != '.npy':
        raise ValueError(f'Signed tensor must be an .npy file inside the analysis output: {rel}')
    with ExitStack() as stack:
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
        if not isinstance(arr, np.memmap):
            if hasattr(arr, 'close'):
                arr.close()
            raise ValueError(f'Expected an NPY array at {path}')
        stack.callback(arr._mmap.close)
        expected_dtype = row.get('dtype')
        if (arr.dtype.kind != 'f' or list(arr.shape) != row.get('shape')
                or (expected_dtype and arr.dtype != np.dtype(expected_dtype))):
            raise ValueError(f"{row['id']}: saved signed tensor dtype or shape disagrees with its record")
        values = arr
        if quantity == 'mean' and not mean:
            # Place the optional staging file on the simulation output volume.
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out)))
            values = _open_accumulator(stack, scratch / 'signed-mean.npy', arr.shape)
            for start in range(0, arr.size, chunk):
                stop = min(arr.size, start + chunk)
                values.flat[start:stop] = arr.flat[start:stop] / count
        stats = raw_stats(values, chunk_size=chunk, sample_size=getattr(args, 'sample_size', 65536),
                          seed=getattr(args, 'seed', 42))
    return {**row, 'temporal_series': row.get('temporal_series') or summed or row['id'],
           'latest_step': row['step'], 'temporal_value': quantity, 'temporal_source_file': rel,
           'temporal_samples': count, 'dtype': arr.dtype.name, 'metrics': stats['metrics']}, stats['charts']
