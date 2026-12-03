"""The release contract and the *observed* Schema 2 member naming convention."""
import itertools
import json
from pathlib import PurePosixPath
import re

from .archives import stream_groups

READER_SHA256 = 'a12db23f5037fbbfd35eb07c19dbea8d2e194a6c1fd76fa5eb31345a3ad01f2f'
CORE_FILES = {'weights.pt': 'W', 'activation.pt': 'A', 'activation_grad.pt': 'dY'}
CORE_PATH = re.compile(r'(?:^|/)(bf16|mxfp8)/module_dump/step_(\d+)/rank_(\d+)/layer_(\d+)/([^/]+)/(weights\.pt|activation\.pt|activation_grad\.pt)$')


def path_identity(name):
    m = CORE_PATH.search(name)
    if m is None:
        return None
    run, step, rank, layer, component, filename = m.groups()
    return dict(run=run, step=int(step), rank=int(rank), layer=int(layer),
                component=component, role=CORE_FILES[filename])


def release_report(root):
    file = root / 'FINAL_REPORT.json'
    if not file.is_file():
        return None
    report = json.loads(file.read_text(encoding='utf-8-sig'))
    collection = report.get('collection', {}) if isinstance(report, dict) else {}
    if not all(isinstance(collection.get(run), dict) and
               collection[run].get('reader_sha256') == READER_SHA256 for run in ('bf16', 'mxfp8')):
        return None
    return report


def contract_entries(root, report, stamp):
    """Predict names from the published contract. Every selected name is checked during streaming."""
    if report is None:
        return None
    archives = {g.name for g in stream_groups(root)}
    contract = report['contract']
    runs = contract['precision']
    if not all(f'{run}.tar.zst' in archives for run in runs):
        return None
    values = itertools.product(runs, contract['collected_steps'], range(contract['ranks']),
                               contract['layers'], contract['modules'], CORE_FILES)
    entries = []
    for run, step, rank, layer, module, filename in values:
        path = (f'{run}.tar.zst/{run}/module_dump/step_{step:04d}/rank_{rank}/'
                f'layer_{layer:02d}/{module}/{filename}')
        entries.append({'path': path, 'fingerprint': stamp, 'bytes': None})
    if len(entries) != contract['core_pt_files'] or len(set(e['path'] for e in entries)) != len(entries):
        return None
    docs = {'FINAL_REPORT.json': report}
    accuracy = root / 'accuracy_result.json'
    if accuracy.is_file():
        docs[accuracy.name] = json.loads(accuracy.read_text(encoding='utf-8-sig'))
    return dict(signature=stamp, entries=entries, documents=docs, issues=[], mode='contract',
                release_schema2=True)


class SelectedGroup:
    """Stop each independent compressed branch as soon as all of its targets were visited."""
    def __init__(self, group, selected):
        self.group = group
        self.name = group.name
        self.selected = selected

    def __iter__(self):
        remaining = set(self.selected)
        iterator = iter(self.group)
        try:
            for member in iterator:
                if member.name in remaining:
                    remaining.remove(member.name)
                    yield member
                    if not remaining:
                        return
        finally:
            if hasattr(iterator, 'close'):
                iterator.close()


def selected_groups(groups, paths):
    by_name = {g.name: set() for g in groups}
    for path in paths:
        p = PurePosixPath(path)
        for parent in (p, *p.parents):
            name = str(parent)
            if name in by_name:
                by_name[name].add(path)
                break
    return [SelectedGroup(g, by_name[g.name]) for g in groups if by_name[g.name]]
