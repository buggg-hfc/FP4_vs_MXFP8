"""SFT v2 shadow observations on a fresh, independent BF16 pretraining trajectory."""
import json
from pathlib import Path

from replay_v2.store import prune_after, write_step

SOURCE_RUN = 'olmoe0924-native-mix-100663296'
REPLAY_RUN = SOURCE_RUN + '-sftmetrics-v2'
CANDIDATES = ('mxfp8_train', 'hif4_thr_3mm', 'nvint4_dy_ts_ue5m3_3mm', 'nvfp4_dy_ts_ue5m3_3mm')


def verify_protocol(output, current):
    from train import fingerprint

    output = output.resolve()
    if output.name != 'bf16' or output.parent.parent.name != REPLAY_RUN:
        raise ValueError(f'Trajectory output must be {REPLAY_RUN}/seed<seed>/bf16')
    source = output.parents[2] / SOURCE_RUN / output.parent.name / 'bf16'
    if source.resolve() == output:
        raise ValueError('Existing baseline and replay resolve to the same directory')
    original = json.loads((source / 'run.json').read_text(encoding='utf8'))
    ignored = {'diagnostics', 'code_sha256'}
    differences = sorted(k for k in original.keys() | current.keys()
                         if k not in ignored and original.get(k) != current.get(k))
    if differences:
        raise ValueError(f'New training protocol differs from original in {differences}. '
                         'Use the original Python environment, GPU topology, data and training settings.')
    side = json.loads((source / 'diagnostic_config.json').read_text(encoding='utf8'))
    if side['run_hash'] != fingerprint(original):
        raise ValueError('Baseline diagnostic config belongs to another run.')
    expected = side['code_sha256']
    copied = json.loads((Path(__file__).parent / 'native_source_hashes.json').read_text(encoding='utf8'))
    for name in copied:
        if copied[name] != expected.get(name):
            raise ValueError(f'Native source {name} differs from the training code recorded by the baseline.')
    plan = current['diagnostics']
    for name in ('operator_interval', 'layers', 'experts', 'sample_seed', 'kl_steps', 'kl_positions', 'kl_weight_samples'):
        if plan[name] != side['diagnostics'][name]:
            raise ValueError(f'Diagnostic configuration differs from the baseline for {name}.')
    return fingerprint(original)


def paths(output):
    return {scheme: output / 'shadow' / scheme for scheme in CANDIDATES}


def make_training_probe(device, step, plan):
    from replay_probe import make_probe
    return make_probe(device=device, step=step, plan=plan, candidates=CANDIDATES)


def prune_shadow(output, step):
    for folder in paths(output).values():
        prune_after(folder, step)


def write_observations(output, step, by_scheme, world):
    folders = {'bf16': output, **paths(output)}
    if folders.keys() != by_scheme.keys():
        raise ValueError('missing an expected BF16 / shadow observation')
    for scheme, folder in folders.items():
        write_step(folder, step, by_scheme[scheme], metadata={
            'scheme': scheme, 'trajectory': 'bf16', 'world': world, 'microbatch': 0,
            'observation': 'training_pre_update_microbatch0'})


def report_shadow(run, spec, bound, tables):
    from replay_v2.report import record_operators
    for scheme, folder in paths(run).items():
        def append(table, step, fields):
            tables.append(table, (f'bf16/shadow/{scheme}', spec['seed'], 'bf16', step) + fields)
        record_operators(folder, {'scheme': scheme}, bound, append)
