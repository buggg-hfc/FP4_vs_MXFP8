"""Same-scheme downstream accuracy for the five OLMoE H20 SFT runs."""
import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
SCHEMES = ("bf16", "mxfp8_train", "hif4_thr_3mm", "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
TASKS = ("gsm8k", "arc_challenge")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def write_once(path, data):
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"评测参数或 checkpoint 已变化，请使用独立的 --out 目录：{path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            output.write(encode(data) + b"\n")
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def completed_prefix(path, rows):
    if not path.exists():
        return 0
    count = 0
    with path.open("rb+") as inp:
        while True:
            pos = inp.tell()
            line = inp.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                inp.truncate(pos)
                inp.flush()
                os.fsync(inp.fileno())
                break
            rec = json.loads(line)
            if count >= len(rows) or rec["id"] != rows[count]["id"] or type(rec["correct"]) is not bool:
                raise ValueError(f"{path}: 样本顺序或结果异常，行 {count+1}")
            count += 1
    return count


def dataset(task, args):
    if task == "gsm8k":
        from downstream_gsm import load_gsm
        return load_gsm(args.gsm_jsonl)
    from downstream_arc import load_arc
    rows, _ = load_arc(args.arc_jsonl)
    return rows


def predict(task, model, tok, rows, args):
    if task == "gsm8k":
        from downstream_gsm import evaluate_gsm_batch
        return evaluate_gsm_batch(model, tok, rows, device="cuda:0", max_new_tokens=args.max_new_tokens)
    from downstream_arc import score_arc
    return list(score_arc(model, tok, rows, device="cuda:0", batch_size=args.arc_choice_batch_size))


def evaluate_task(folder, protocol, rows, task, model_factory, tok, args):
    """Hold the scheme-level lock in caller. Restart a partial batch in its original shape."""
    folder.mkdir(parents=True, exist_ok=True)
    pred = folder / "predictions.jsonl"
    if pred.is_file() and not (folder / "protocol.json").is_file():
        raise ValueError(f"缺少逐题结果的评测配置：{folder}")
    write_once(folder / "protocol.json", protocol)
    n = completed_prefix(pred, rows)
    if n == len(rows):
        print(f"{folder.parent.name}/{task}: 已完成 {n} 题", flush=True)
        return
    model = model_factory()
    batch = args.batch_size if task == "gsm8k" else 1
    print(f"{folder.parent.name}/{task}: 从 {n}/{len(rows)} 题继续", flush=True)
    last_print = 0.
    with pred.open("ab") as out:
        for start in range(n - n % batch, len(rows), batch):
            group = rows[start:start+batch]
            results = list(predict(task, model, tok, group, args))
            if len(results) != len(group) or any(
                r["id"] != x["id"] or type(r.get("correct")) is not bool for r, x in zip(results, group)
            ):
                raise ValueError("评分输出与题目不匹配")
            for result in results[max(0, n-start):]:
                out.write(encode(result) + b"\n")
            out.flush()
            os.fsync(out.fileno())
            n = start + len(group)
            if time.monotonic() - last_print >= 30 or n == len(rows):
                print(f"{folder.parent.name}/{task}: {n}/{len(rows)}", flush=True)
                last_print = time.monotonic()


@contextlib.contextmanager
def scheme_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".eval.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"相同格式的评测正在运行：{folder}") from None
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code", type=Path, default=Path.home()/"lz/olmoe-sft-code/olmoe_native")
    p.add_argument("--root", type=Path, help="含五种训练格式子目录的正式 SFT seed 目录")
    training_base = Path(os.environ.get("WGBIAS_BASE", "/mnt/nvme1n1/wgbias"))
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get("MODEL_DIR",training_base/"models/OLMoE-1B-7B-0924")))
    p.add_argument("--out", type=Path, help="独立评测输出，默认在 --root 下")
    p.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=["gsm8k"])
    p.add_argument("--batch-size",type=int,default=8,help="GSM8K 一批的题数")
    p.add_argument("--arc-choice-batch-size",type=int,default=4,help="ARC 一次前向的选项数")
    p.add_argument("--max-new-tokens",type=int,default=512)
    p.add_argument("--limit",type=int,default=0,help="每个任务仅评前 N 题，用于小样本试跑")
    p.add_argument("--gsm-jsonl",type=Path,default=HERE/"data/gsm8k_test.jsonl")
    p.add_argument("--arc-jsonl",type=Path,default=HERE/"data/arc_challenge_test.jsonl")
    p.add_argument("--check",action="store_true",help="离线检查数据、checkpoint 和 tokenizer，不加载模型到 GPU")
    args=p.parse_args()
    if min(args.batch_size,args.arc_choice_batch_size,args.max_new_tokens)<1 or args.limit<0:
        p.error("batch size 和生成上限必须为正，limit 不能为负")
    if args.root is None:
        run_path = Path("runs")/os.environ.get("RUN_NAME", "olmoe_sft_h20")/"OLMoE-1B-7B-0924"/("seed"+os.environ.get("TRAIN_SEED", "42"))
        if "SFT_WORK" in os.environ:
            args.root = Path(os.environ["SFT_WORK"])/run_path
        else:
            candidates = [base/run_path for base in (Path("/mnt/nvme2n1")/Path.home().name/"olmoe-sft", training_base)]
            existing = list(dict.fromkeys(path.resolve() for path in candidates if path.is_dir()))
            if len(existing) > 1:
                p.error("有多个 SFT 结果目录，请用 --root 选择本轮实验")
            args.root = existing[0] if existing else candidates[0]
    args.root=args.root.expanduser().resolve()
    args.code=args.code.expanduser().resolve()
    if not args.root.is_dir() or not (args.code/"sft_train.py").is_file():
        p.error(f"请检查 --root {args.root} 和 --code {args.code}")
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.schemes)) != len(args.schemes):
        p.error("重复的任务或格式")
    out=(args.out or (args.root/"downstream_accuracy"/(f"first-{args.limit}" if args.limit else "full"))).resolve()
    if out == args.root or any(out.is_relative_to(args.root/s) for s in SCHEMES):
        p.error("--out 请使用独立评测目录")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    sys.path.insert(0,str(args.code.expanduser().resolve()))
    from downstream_model import inspect_checkpoint, load_tokenizer, load_model
    from diagnostic_kl import protocol_signature
    from downstream_summary import publish
    datasets={t:dataset(t,args) for t in args.tasks}
    hashes={t:hashlib.sha256(encode(rows)).hexdigest() for t,rows in datasets.items()}
    infos={s:inspect_checkpoint(args.root/s,s) for s in args.schemes}
    for scheme,info in infos.items():
        print(f"{scheme}: step={info['step']} tag={info['tag']}",flush=True)
    for task,rows in datasets.items():
        print(f"{task}: {len(rows)} 题 SHA256={hashes[task]}",flush=True)
    if args.check:
        for info in infos.values():
            load_tokenizer(args.model_dir, info)
        print("CHECK_PASS",flush=True)
        return
    import torch
    import transformers
    if torch.cuda.device_count()!=1:
        p.error("每个进程独占一张可见 GPU，请先设置 CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        p.error("设备需要原生 BF16 支持")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    eval_sources={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                  for name in ("downstream_gsm.py","downstream_arc.py","downstream_model.py","eval_downstream.py")}
    for scheme,info in infos.items():
        run=args.root/scheme
        spec=json.loads((run/"run.json").read_text())
        folder=out/scheme
        net=None
        def get_model():
            nonlocal net
            if net is None:
                print(f"加载 {scheme} 的最终 SFT 权重到 {torch.cuda.get_device_name(0)}",flush=True)
                net=load_model(run,info,"cuda:0")
            return net
        try:
            with scheme_lock(folder),torch.inference_mode():
                tok=load_tokenizer(args.model_dir,info)
                for task,full in datasets.items():
                    rows=full[:args.limit] if args.limit else full
                    settings={"torch":str(torch.__version__),"transformers":transformers.__version__,
                              "device_model":torch.cuda.get_device_name(0),"eval_code_sha256":eval_sources,
                              "precision_backend":"native_bf16","mode":"own_scheme","few_shot":0}
                    if task=="gsm8k":
                        settings.update(batch_size=args.batch_size,max_new_tokens=args.max_new_tokens,
                                        decoding="greedy",metric="strict_final_numeric_exact_match")
                    else:
                        settings.update(choice_batch_size=args.arc_choice_batch_size,metric="choice_text_loglikelihood_sum_and_per_token")
                    protocol=dict(version=1,scheme=scheme,task=task,seed=spec["seed"],step=info["step"],
                                  checkpoint_tag=info["tag"],run_hash=info["run_hash"],base_sha256=spec["pretrained"]["sha256"],
                                  training_protocol_sha256=protocol_signature(run,spec),tokenizer_sha256=info["tokenizer_sha256"],
                                  train_sha256=spec["train_sha256"],valid_sha256=spec["valid_sha256"],dataset_sha256=hashes[task],
                                  count=len(rows),full_count=len(full),settings=settings)
                    evaluate_task(folder/task,protocol,rows,task,get_model,tok,args)
                    publish(out)
        finally:
            net=None
            gc.collect()
            torch.cuda.empty_cache()
    print("完成，汇总目录",out,flush=True)

if __name__=="__main__":
    main()
