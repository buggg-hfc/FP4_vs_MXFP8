"""Match committed band summaries to their original output-pair rows."""
import gzip
import hashlib
import json

from overall_bands import Bands
from overall_full_bands import FullBands

META = ('layer','rank','component','expert','microbatch','step','run','direction',
        'role','boundary','kind','quant_part')


def digest_config(name, config):
    string = json.dumps([name, config], ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(string.encode()).hexdigest()[:32]


def config_signature(report):
    for path in (report / 'configuration.json', report.parent / 'configuration.json'):
        if path.is_file():
            return digest_config('deepseek-common-input-v1', json.loads(path.read_text(encoding='utf-8')))
    return None


def supplement_signature(folder):
    path = folder / 'configuration.json'
    if path.is_file():
        config = json.loads(path.read_text(encoding='utf-8'))
        if config.get('schema') != 'deepseek-full-bands-scope-v1':
            raise ValueError(f'无法识别补算配置 {path}')
        return digest_config('full-band-supplement-v1', config)
    return None


class Supplement:
    def __init__(self, folder, scope, signature, supplement_binding):
        self.rows = {}
        self.exists = False
        self.binding = None
        if folder is None:
            return
        layer, rank, component = scope
        path = folder / 'checkpoints' / f'layer_{layer:02d}' / f'rank_{rank}' / f'{component}.json.gz'
        if not path.is_file():
            return
        self.exists = True
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
        if (data.get('schema') != 'deepseek-full-bands-scope-v1'
                or tuple(data.get('scope', ())) != scope or data.get('status') != 'success'):
            raise ValueError(f'分段补算检查点的版本、位置或状态不符 {path}')
        if not signature or data.get('signature') != signature:
            raise ValueError(f'原回放与分段检查点的签名不符或缺失 {path}。若单独复制报告，请一并复制原 configuration.json。')
        self.binding = data.get('band_signature')
        if supplement_binding and self.binding != supplement_binding:
            raise ValueError(f'分段检查点与其他补算记录的版本或计算配置不符 {path}')
        for row in data['rows']:
            ident = row['id']
            if ident in self.rows:
                raise ValueError(f'分段补算中存在重复的输出 ID {ident}')
            self.rows[ident] = row

    def take(self, record):
        if not self.exists:
            return None
        ident = record['id']
        row = self.rows.pop(ident, None)
        if (row is None or any(k not in row or row[k] != record.get(k) for k in META)
                or not isinstance(row.get('bands'), dict)):
            raise ValueError(f'分段补算记录不能与原算子输出配对 {ident}')
        return row['bands']

    def check_consumed(self, scope):
        if self.rows:
            raise ValueError(f'分段补算检查点含有原回放中未找到的输出 {scope}')


class OutputBands:
    def __init__(self):
        self.legacy = Bands()
        self.full = FullBands()

    def add(self, charts, extra):
        self.legacy.add(charts)
        self.full.add(extra)

    def merge(self, other):
        self.legacy.merge(other.legacy)
        self.full.merge(other.full)

    def finish(self):
        original = self.legacy.finish()
        full = self.full.finish()
        for name, family in original.items():
            added = full[name]
            if family['labels'] != added['labels'] or family['records'] != added['records']:
                raise ValueError('两套分段统计的位置或分段标签不一致')
            family['full_records'] = added['full_records']
            if added['full_records'] == family['records']:
                family['metrics'].update(added['metrics'])
                family['metric_support'].update(added['metric_support'])
        return original
