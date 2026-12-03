#!/usr/bin/env python3
"""Print signed dW tensor-sum statistics from completed scope checkpoints, even during a run."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

DEFAULT_OUT = Path('/data/lz/jia_austin_data/deepseek_bf16_pseudoquant')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT,help='run_pseudoquant.py 的结果目录')
    p.add_argument('--step',type=int,help='累计前缀的末步')
    p.add_argument('--layer',type=int)
    p.add_argument('--rank',type=int)
    p.add_argument('--expert',type=int)
    p.add_argument('--component')
    p.add_argument('--scheme')
    p.add_argument('--complete-only',action='store_true',help='仅显示已覆盖全部请求步的最终累计结果')
    args=p.parse_args(argv)
    source=args.out/'checkpoints'
    if not source.is_dir():
        sys.exit(f'{source} 尚未产生位置检查点')
    writer=csv.writer(sys.stdout,dialect='excel-tab',lineterminator='\n')
    writer.writerow(('scheme','layer','rank','component','expert','microbatch','step','sampled_steps',
                     'valid/numel','sum_mean','sum_min','sum_max','sum_rms','sum_std'))
    count=0
    for path in sorted(source.glob('layer_*/rank_*/*.json.gz')):
        if args.layer is not None and path.parent.parent.name!=f'layer_{args.layer:02d}':
            continue
        if args.rank is not None and path.parent.name!=f'rank_{args.rank}':
            continue
        if args.component and path.name!=args.component+'.json.gz':
            continue
        with gzip.open(path,'rt',encoding='utf8') as f:
            data=json.load(f)
        for r in data['rows']:
            if r.get('kind')!='temporal' or r.get('role')!='dW' or r.get('boundary')!='raw_gemm':
                continue
            if args.step is not None and r['step']!=args.step:
                continue
            if args.expert is not None and r.get('expert')!=args.expert:
                continue
            if args.scheme and r.get('run')!=args.scheme:
                continue
            if args.complete_only and (r.get('sampled_steps')!=r.get('expected_steps') or r.get('missing_steps')):
                continue
            m=r['metrics']
            writer.writerow([r['run'],r['layer'],r['rank'],r['component'],
                             'dense' if r.get('expert') is None else r['expert'],r['microbatch'],
                             r['step'],','.join(map(str,r['sampled_steps'])),
                             f"{m['temporal_valid_count']}/{m['temporal_numel']}",
                             *(m['temporal_sum_'+k] for k in ('mean','min','max','rms','std'))])
            count+=1
    if not count:
        print('当前已提交的位置中没有符合筛选的 dW 累计结果。',file=sys.stderr)


if __name__=='__main__':
    try:
        main()
    except BrokenPipeError:
        pass
