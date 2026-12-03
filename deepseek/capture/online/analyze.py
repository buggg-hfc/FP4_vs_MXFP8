#!/usr/bin/env python3
"""Offline inspection and numerical analysis of paired DeepSeek training captures."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys

from deepseek_numeric.pipeline import inventory, process, log


def main():
    parser=argparse.ArgumentParser(description='DeepSeek BF16 / MXFP8 离线分析')
    sub=parser.add_subparsers(dest='command',required=True)
    for op,desc in [('inventory','分卷、张量成员和 JSON 元数据清单'),('analyze','原始分布、配对误差及交互图册')]:
        p=sub.add_parser(op,help=desc)
        p.add_argument('--root',required=True,type=Path,help='数据集顶层目录，包含两个运行的分卷或已解压目录')
        p.add_argument('--out',required=True,type=Path,help='结果目录，放在数据集外')
        p.add_argument('--work-dir',type=Path,help='临时成员及配对缓存，默认 OUT/work')
        p.add_argument('--refresh-inventory',action='store_true',help='强制重建归档清单')
        if op=='inventory':
            continue
        for opt in ('steps','ranks','layers','components','roles','experts','microbatches','runs','phases','consumer-roles'):
            p.add_argument('--'+opt,help='逗号分隔，支持 * 或 ? 模式')
        p.add_argument('--scan-inventory',action='store_true',help='强制从实际归档清单选取成员，并读取已保存的运行报告')
        p.add_argument('--path-glob',default='*',help='按归档逻辑路径匹配')
        p.add_argument('--rules',type=Path,help='路径/键映射及已确认的 MXFP8 解码 JSON')
        p.add_argument('--chunk-size',type=int,default=262144,help='一次计算的元素数')
        p.add_argument('--sample-size',type=int,default=131072,help='一般浮点分位数与误差分段采样上限')
        p.add_argument('--seed',type=int,default=42)
        p.add_argument('--cache-gib',type=float,default=12,help='待配对输入的磁盘预算（GiB）')
        p.add_argument('--temporal-cache-gib',type=float,default=16,help='跨步输入暂存预算（GiB）。超过预算的张量对按需从源文件回读')
        p.add_argument('--progress-every',type=int,default=10,help='每 N 个候选成员打印进度')
        p.add_argument('--raw-only',action='store_true',help='只做两条运行各自的分布统计')
        p.add_argument('--require-ids',action='store_true',help='仅对有样本或 token 身份证据的激活做坐标配对')
        p.add_argument('--aligned-rows',action='store_true',help='已由操作者确认相应样本、token、专家顺序与路由坐标')
        p.add_argument('--temporal',action='store_true',help='对所有选中且坐标可配对的张量累加 MXFP8−BF16，按原形状保存最终 FP64 和')
        p.add_argument('--temporal-positions',choices=['verified','slots'],default='verified',help='verified 要求参数坐标或跨步相同的样本/路由证据；slots 按等形数组下标跟踪，跨步可来自不同 token')
        p.add_argument('--expected-steps',help='逗号分隔的预期采样步编号，默认使用采集契约或清单中选中的步')
        p.add_argument('--keep-latest',action='store_true',help='兼容旧命令；--temporal 已默认保存最终 signed_sum.npy')
        p.add_argument('--save-temporal-mean',action='store_true',help='另存逐坐标时间平均张量 signed_mean.npy')
    args=parser.parse_args()
    root,out=args.root.expanduser().resolve(),args.out.expanduser().resolve()
    work=(args.work_dir or out/'work').expanduser().resolve()
    if not root.is_dir():
        parser.error(f'数据目录未找到 {root}')
    if any(p==root or root in p.parents for p in (out,work)):
        parser.error('请将 --out 和 --work-dir 放在数据集目录之外，以免再次扫描自身输出')
    out.mkdir(parents=True,exist_ok=True); work.mkdir(parents=True,exist_ok=True)
    with ExitStack() as ctx:
        fp=ctx.enter_context((out/'.analysis.lock').open('a'))
        try:
            fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('该结果目录已有分析进程正在写入')
        if args.command=='analyze':
            if min(args.sample_size,args.chunk_size,args.progress_every,args.cache_gib,args.temporal_cache_gib)<=0:
                parser.error('样本数、分块、进度间隔、缓存上限必须为正')
            if (args.keep_latest or args.save_temporal_mean) and not args.temporal:
                parser.error('--keep-latest 或 --save-temporal-mean 需要 --temporal')
            if args.require_ids and args.aligned_rows:
                parser.error('--require-ids 与 --aligned-rows 请选一种')
            rules=json.loads(args.rules.read_text(encoding='utf-8-sig')) if args.rules else []
            if isinstance(rules,dict):
                rules=rules['rules']
            if not isinstance(rules,list) or any(not isinstance(r,dict) for r in rules):
                parser.error('映射表应为 JSON 数组或含 rules 数组的对象')
            args.expected=None
            if args.expected_steps is not None:
                try:
                    args.expected=[int(s.strip()) for s in args.expected_steps.split(',')]
                except ValueError:
                    parser.error('--expected-steps 需要非负整数列表，如 1,15,30')
                if min(args.expected) < 0 or len(set(args.expected)) != len(args.expected):
                    parser.error('--expected-steps 中有负数或重复的步编号')
        idx=inventory(root,out,work,args.refresh_inventory,use_contract=args.command=='analyze' and not args.scan_inventory)
        if args.command=='inventory':
            log(f"已列出 {len(idx['entries'])} 个成员，清单 {out/'members.csv'}")
            return 0
        return process(args,idx,root,out,work,rules)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,ImportError) as exc:
        print(f'分析未完成：{exc}',file=sys.stderr,flush=True)
        sys.exit(1)
