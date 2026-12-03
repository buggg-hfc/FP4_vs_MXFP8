"""Write an offline, filterable report. All assets are local to the report directory."""
import hashlib
import json
import math
from pathlib import Path


_ASSETS = Path(__file__).with_name('dashboard_assets')


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    return value


def _json(value):
    # Input names may come from user-supplied paths or tensor keys.
    return json.dumps(_clean(value), ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).replace('<', '\\u003c')


def render_dashboard(out_dir, records):
    """Create index.html and optional chart sidecars, and return the index path.

    An input record has scalar metadata and a metrics dict. Charts can be supplied
    inline under charts or as a prewritten local chart_js plus chart_keys list.
    Each external JS assigns window.DSN_CHARTS[record_id] to its chart mapping.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    index_records = []
    for record in records:
        item = {k: v for k, v in record.items() if k != 'charts'}
        item['id'] = str(record['id'])
        charts = record.get('charts')
        if charts is not None and not item.get('chart_js'):
            item['chart_keys'] = list(charts)
            if charts:
                digest = hashlib.sha256(item['id'].encode('utf-8')).hexdigest()[:24]
                rel = Path('dashboard_charts') / f'{digest}.js'
                (directory / rel).parent.mkdir(exist_ok=True)
                (directory / rel).write_text('window.DSN_CHARTS[' + _json(item['id'])
                                              + ']=' + _json(charts) + ';', encoding='utf-8')
                item['chart_js'] = rel.as_posix()
        index_records.append(item)
    page = (_ASSETS / 'page.html').read_text(encoding='utf-8')
    page = page.replace('/* DASHBOARD_STYLE */', (_ASSETS / 'style.css').read_text(encoding='utf-8'))
    script = '\n'.join((_ASSETS / name).read_text(encoding='utf-8') for name in ('pool.js', 'app.js'))
    page = page.replace('/* DASHBOARD_SCRIPT */', script)
    page = page.replace('<!-- DASHBOARD_DATA -->', _json(index_records))
    index = directory / 'index.html'
    temporary = directory / 'index.html.tmp'
    temporary.write_text(page, encoding='utf-8')
    temporary.replace(index)
    return index
