"""Reuse committed v2 CUDA/CPU-statistics scopes when switching to CUDA statistics."""
import errno
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from deepseek_numeric.pipeline import digest

# Production Python file hash from the NV scale fix release of the original toolkit.
NVFIX_CODE = '761e4edb6117f034556c22399c47278cfbe12ab0464747f910244a6ed684afeb'


def _compatible(old, new):
    if old.get('code') != NVFIX_CODE:
        raise ValueError('源结果未使用已核对的 V100 NV 尺度修复版，无法复用。请检查 --reuse-from。')
    if old['options'].get('device') != 'cuda' or new['options'].get('stats_device') != 'cuda':
        raise ValueError('复用适用于由旧版 CUDA 回放切换为新版 CUDA 统计。')
    for key in ('source','bf16_signature','contract','numerical_recipe','schemes'):
        if old.get(key) != new.get(key):
            raise ValueError(f'源任务的 {key} 与本次配置不同，无法复用。')
    for key, value in old['options'].items():
        if key not in new['options'] or new['options'][key] != value:
            raise ValueError(f'源任务的 {key} 与本次配置不同，无法复用。')
    for key in ('torch','cuda_build','matmul_precision','allow_tf32','gemm_accumulator','temporal_accumulator'):
        if old['cuda_execution'].get(key) != new['cuda_execution'].get(key):
            raise ValueError(f'两次 CUDA 回放的 {key} 不同。')
    def models(config):
        return {(d['name'],tuple(d['capability'])) for d in config['cuda_execution']['devices']}
    if models(old) != models(new):
        raise ValueError('两次回放的 GPU 型号或计算能力不同。')


def _link_chart(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return
    except FileExistsError:
        if target.samefile(source):
            return
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM, errno.EMLINK):
            raise
    # Publish a new link/copy atomically. A previous interrupted import may
    # already have created the destination; other scopes use disjoint IDs.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp)/'chart'
        try:
            os.link(source, staged)
        except OSError as err:
            if err.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM, errno.EMLINK):
                raise
            shutil.copyfile(source, staged)
        staged.replace(target)


def reuse_completed(source_out, target_out, config, signature, scopes):
    from run_pseudoquant import checkpoint, is_commit, scope_name
    source, target = Path(source_out).resolve(), Path(target_out).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError('--reuse-from 与 --out 应使用独立目录。')
    old = json.loads((source/'configuration.json').read_text(encoding='utf8'))
    _compatible(old, config)
    old_sig = digest('deepseek-common-input-v1', old)
    linked = 0
    for scope in scopes:
        if is_commit(target,scope,signature):
            continue
        path = checkpoint(source,scope)
        if not path.is_file():
            continue
        try:
            with gzip.open(path,'rt',encoding='utf8') as stream:
                data = json.load(stream)
            if (data['signature'] != old_sig or data['scope'] != list(scope)
                    or data['status'] != 'success' or not data['rows']):
                continue
            charts = {}
            for row in data['rows']:
                row['statistics_device'] = 'cpu'
                if not row.get('chart_js'):
                    continue
                key = row['id']
                rel = row['chart_js']
                if not re.fullmatch(r'[0-9a-f]{32}',key) or rel != f'charts/{key[:2]}/{key}.js':
                    raise ValueError('图表路径与记录 ID 不一致')
                src = source/'report'/rel
                if not src.is_file() or src.stat().st_size != data['chart_bytes'][rel]:
                    raise ValueError(f'图表缺失或不完整 {rel}')
                charts[rel] = src
        except (OSError,EOFError,KeyError,TypeError,ValueError) as exc:
            print(f'原检查点 {scope_name(scope)} 将重新计算：{exc}',flush=True)
            continue
        for rel, src in charts.items():
            _link_chart(src,target/'report'/rel)
        data.update(signature=signature,statistics_device='cpu',
                    reused_from=dict(path=str(source),signature=old_sig,code=old['code']))
        dest = checkpoint(target,scope)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix('.gz.partial')
        with gzip.open(tmp,'wt',encoding='utf8',compresslevel=2) as f:
            json.dump(data,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        tmp.replace(dest)
        linked += 1
        if linked == 1 or linked % 16 == 0:
            print(f'已接续 {linked} 个旧版成功位置，最近为 {scope_name(scope)}',flush=True)
    return linked
