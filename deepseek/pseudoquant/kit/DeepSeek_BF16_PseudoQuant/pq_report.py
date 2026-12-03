"""Publish a local, multi-scheme DeepSeek pseudoquantization report."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

from deepseek_numeric import dashboard
from deepseek_numeric.pipeline import js


HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'pq_dashboard_assets'
SELECTORS = ('run', 'kind', 'direction', 'role', 'boundary', 'quant_part', 'step', 'layer', 'component')
METRIC_PREFIX = ('kind', 'run', 'step', 'rank', 'layer', 'component', 'expert', 'microbatch',
                 'role', 'direction', 'boundary', 'quant_part', 'phase', 'consumer_role', 'name', 'shape')
TEMPORAL_COLUMNS = (
    'scheme', 'run', 'step', 'rank', 'layer', 'component', 'expert', 'microbatch',
    'role', 'direction', 'boundary', 'quant_part', 'side', 'shape', 'temporal_series',
    'temporal_positions', 'temporal_alignment', 'sampled_steps', 'expected_steps',
    'missing_steps', 'coverage_status', 'latest_step', 'temporal_samples', 'temporal_numel',
    'temporal_valid_count', 'temporal_excluded_count', 'temporal_sum_mean', 'temporal_sum_min',
    'temporal_sum_max', 'temporal_sum_rms', 'temporal_sum_std', 'temporal_relative_l2',
    'temporal_signal_alpha', 'id',
)


def _flat(row):
    fields = {k:v for k,v in row.items() if k not in ('metrics','charts','chart_keys','chart_js')}
    return {**fields,**row['metrics']}


def _csv_cells(row):
    return {k:js(v) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()}


def _csv_rows(path, keys, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(keys))
        writer.writeheader()
        for row in rows:
            writer.writerow(_csv_cells(row))


def _json_rows(path):
    with path.open(encoding='utf-8') as fp:
        for line in fp:
            yield json.loads(line)


def _index_part(temp, members, scope):
    tmp = temp/'part.js'
    with tmp.open('w',encoding='utf-8') as index:
        index.write('window.DSPQ_CHUNK(')
        dashboard._write_index(index, members)
        index.write(');\n')
    digest = hashlib.sha256()
    with tmp.open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            digest.update(block)
    rel = Path('index_parts') / (digest.hexdigest()[:32]+'.js')
    tmp.replace(temp/rel)
    return {**scope,'file':rel.as_posix(),'count':len(members)}


def _html(temp, parts, status, issues):
    page = (ASSETS/'page.html').read_text(encoding='utf-8')
    style = (Path(dashboard.__file__).with_name('dashboard_assets')/'style.css').read_text(encoding='utf-8')
    page = page.replace('/* DASHBOARD_STYLE */',style)
    manifest = dashboard._json({'parts':parts,'status':status,'issues':issues})
    page = page.replace('<!-- DASHBOARD_DATA -->', manifest)
    script = '\n'.join((ASSETS/name).read_text(encoding='utf-8') for name in
                       ('scope_index.js','pool.js','app.js'))
    script = ('(async function(){\n' + script + '\n})().catch(error=>{'
              'document.getElementById("scope").textContent=String(error);'
              'document.getElementById("plotState").textContent=String(error);});')
    (temp/'index.html').write_text(page.replace('/* DASHBOARD_SCRIPT */',script),encoding='utf-8')


def publish(out, checkpoints, summary):
    """Merge completed scope checkpoints while keeping only one scope's rows in RAM.

    Chart sidecars have already been written to out/report by each worker.
    The HTML fetches a packed numerical index from each requested scope on demand.
    """
    report = Path(out)/'report'
    report.mkdir(parents=True,exist_ok=True)
    dims = dict.fromkeys(METRIC_PREFIX)
    issue_fields = dict.fromkeys(('severity','status','reason',*METRIC_PREFIX))
    stats = Counter()
    issues = Counter()
    coverage = defaultdict(Counter)
    parts = []
    ids = set()
    with tempfile.TemporaryDirectory(prefix='.pq-report-',dir=report) as name:
        staged = Path(name)
        (staged/'index_parts').mkdir()
        records_path = staged/'records.jsonl'
        issue_path = staged/'issue_rows.jsonl'
        with (records_path.open('w',encoding='utf-8') as records,
              issue_path.open('w',encoding='utf-8') as notes,
              (staged/'e_delta.csv').open('w',encoding='utf-8-sig',newline='') as delta):
            delta_writer = csv.DictWriter(delta, fieldnames=TEMPORAL_COLUMNS)
            delta_writer.writeheader()
            for check in checkpoints:
                with gzip.open(check,'rt',encoding='utf-8') as file:
                    payload = json.load(file)
                rows = payload['rows']
                for row in rows:
                    if row['id'] in ids:
                        raise ValueError(f'重复的统计记录 ID {row["id"]}')
                    ids.add(row['id'])
                    if row.get('chart_keys'):
                        rel = Path(row['chart_js'])
                        if rel.is_absolute() or '..' in rel.parts or not (report/rel).is_file():
                            raise ValueError(f'统计记录 {row["id"]} 缺少图表 {rel}')
                    records.write(js(row)+'\n')
                    flat = _flat(row)
                    dims.update(dict.fromkeys(flat))
                    if row['kind'] == 'temporal':
                        flat['scheme'] = row['run']
                        delta_writer.writerow(_csv_cells({k:flat.get(k) for k in TEMPORAL_COLUMNS}))
                    stats[row['kind']] += 1
                    slot = coverage[tuple(row.get(k) for k in SELECTORS)]
                    metrics = row['metrics']
                    slot['records'] += 1
                    slot['elements'] += math.prod(row['shape']) if isinstance(row.get('shape'),(list,tuple)) else 0
                    valid = next((metrics[k] for k in ('paired_finite_count','temporal_valid_count','finite_count')
                                  if k in metrics),0)
                    slot['finite_or_valid_coordinates'] += int(valid or 0)
                if rows:
                    scope = {k:rows[0].get(k) for k in ('layer','rank','component')}
                    parts.append(_index_part(staged,rows,scope))
                for issue in payload.get('issues',[]):
                    if not isinstance(issue,dict):
                        issue = {'reason':str(issue)}
                    issue_fields.update(dict.fromkeys(issue))
                    issues[issue.get('severity','unspecified')] += 1
                    notes.write(js(issue)+'\n')
            # Each packed part covers exactly one layer/rank/component scope.
        parts.sort(key=lambda p:(p.get('layer') or 0,p.get('rank') or 0,str(p.get('component') or '')))
        _csv_rows(staged/'metrics.csv',dims,(_flat(r) for r in _json_rows(records_path)))
        _csv_rows(staged/'issues.csv',issue_fields,_json_rows(issue_path))
        ckeys = (*SELECTORS,'records','elements','finite_or_valid_coordinates')
        _csv_rows(staged/'coverage.csv',ckeys,({**dict(zip(SELECTORS,k)),**v} for k,v in coverage.items()))
        _html(staged,parts,summary.get('status'),dict(issues))
        final = {**summary, 'record_kinds':dict(stats),'issue_counts':dict(issues),
                 'total_records':sum(stats.values()),'scope_index_parts':len(parts)}
        (staged/'summary.json').write_text(js(final)+'\n',encoding='utf-8')
        shared = report/'index_parts'
        shared.mkdir(exist_ok=True)
        for file in (staged/'index_parts').iterdir():
            file.replace(shared/file.name)
        for name in ('records.jsonl','metrics.csv','e_delta.csv','issues.csv','coverage.csv','index.html','summary.json'):
            (staged/name).replace(report/name)
        live = {Path(p['file']).name for p in parts}
        for file in shared.glob('*.js'):
            if file.name not in live:
                file.unlink()
    return final
