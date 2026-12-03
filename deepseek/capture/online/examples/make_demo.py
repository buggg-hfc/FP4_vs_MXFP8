"""Create an explicitly synthetic two-step dump for a local end-to-end walkthrough.

Only NumPy and either a zstd executable or Python zstandard are required.
Usage: python examples/make_demo.py /tmp/deepseek_synthetic
"""

import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np


def bf16(x):
    """Round finite float32 to BF16, carried losslessly in a NumPy float32 array."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def encoded_numpy(x):
    stream = io.BytesIO()
    if isinstance(x, dict):
        np.savez(stream, **x)
    else:
        np.save(stream, x, allow_pickle=False)
    return stream.getvalue()


def json_data(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


def tensor_members(run):
    candidate = run == "mxfp8"
    for step in (1, 15):
        base = f"synthetic_demo/step_{step:02}"
        # Explicit synthetic source metrics. Nothing is inferred from saved activations.
        yield f"{base}/train_metrics.json", json_data({
            "synthetic": True, "run": run, "step": step, "phase": "train",
            "loss": 2.5 - .02*step + .015*candidate,
            "valid_tokens": 16,
        })
        for rank in (0, 1):
            token_ids = np.arange(8, dtype=np.int64).reshape(1, 8) + step*16 + rank*8
            prefix = f"{base}/rank_{rank}/microbatch_0"
            for layer in (0, 1):
                component = ("attn.wq_a", "attn.wq_b")[layer]
                path = f"{prefix}/layer_{layer:02}/{component}"
                rng = np.random.default_rng(step*100 + rank*10 + layer)
                act = rng.normal(size=(1,8,64)).astype("f4") * (layer+1)
                act[0,0,0] = 25.0 * (rank+1)
                grad = rng.normal(0, .004, size=act.shape).astype("f4")
                grad[abs(grad) < .002] = 0
                dw = rng.normal(0, .06, size=(32,64)).astype("f4")
                # The candidate's perturbation is reproducible and synthetic. It is
                # intended to exercise plots and reporting, not emulate a training run.
                shot = {"activation":act, "activation_grad":grad, "weight_grad":dw}
                values = {"token_ids": token_ids}
                for k, x in shot.items():
                    perturb = np.where(x == 0, 0, rng.normal(0, .012, x.shape)*np.abs(x))
                    values[k] = bf16(x + candidate * perturb)
                yield path + "/capture.npz", encoded_numpy(values)

            logits_rng = np.random.default_rng(202 + rank + step)
            logits = logits_rng.normal(0, 1, (1,8,32))
            logits[...,0] += candidate*.125
            yield f"{prefix}/layer_01/lm_head/logits.npz", encoded_numpy({
                "logits":bf16(logits), "token_ids":token_ids,
            })

    # A stored code/scale pair with verifiable semantics. The reference uses
    # the same decoded values; the intended paired max error is exactly zero.
    path = "synthetic_demo/step_01/rank_0/microbatch_0/layer_00/attn.wo"
    codes = np.tile(np.array([0,56,60,64,184,188,192,48], dtype="u1"), (3,8))
    scales = np.array([[126,127], [125,128], [128,127]], dtype="u1")
    meta = {"synthetic":True, "sample_ids":[4,5,6], "token_ids":[40, 50, 60]}
    if candidate:
        meta["mx_encoding"] = {
            "data_key": "codes", "scale_key":"scales", "element_format":"e4m3fn",
            "scale_encoding":"e8m0", "block_size":32, "axis":-1, "scale_layout":"compact",
        }
        payload = encoded_numpy({"codes":codes, "scales":scales})
        suffix = ".npz"
    else:
        values = np.tile(np.array([0.,1.,1.5,2.,-1.,-1.5,-2.,.5]), (3,8))
        mult = np.exp2(scales.astype(float)-127)
        payload = encoded_numpy(bf16(values * np.repeat(mult,32,axis=1)))
        suffix = ".npy"
    yield path+"/meta.json", json_data(meta)
    yield path+"/activation"+suffix, payload

    # Same shape and expert ID but permuted token rows. This pair must be held back.
    expert = "synthetic_demo/step_15/rank_1/microbatch_0/layer_01/ffn.experts.3.w1"
    ids = np.array([102, 105, 111])
    x = np.arange(24).reshape(3,8)
    order = [0,2,1] if candidate else [0,1,2]
    yield expert+"/activation.npz", encoded_numpy({
        "activation":bf16(x[order]), "expert_token_indices":ids[order],
        "sample_ids":np.array([204]),
    })
    if not candidate:
        yield "synthetic_demo/step_15/rank_0/microbatch_0/layer_01/attn.wk/weight.npy", encoded_numpy(bf16([1., 2.]))


def compress(data):
    cmd = shutil.which("zstd")
    if cmd:
        return subprocess.run([cmd, "-q", "-3", "-c"], input=data,
                              stdout=subprocess.PIPE, check=True).stdout
    try:
        from zstandard import ZstdCompressor
    except ImportError as exc:
        raise SystemExit("生成合成样例需要 zstd 命令或 Python 包 zstandard") from exc
    return ZstdCompressor(level=3, write_checksum=True).compress(data)


def main():
    parser = argparse.ArgumentParser(description="生成两个合成运行分卷；所用数值与真实模型无关")
    parser.add_argument("dest", type=Path, help="新目录或空目录")
    args = parser.parse_args()
    if args.dest.exists() and any(args.dest.iterdir()):
        parser.error("合成样例请写入新目录或空目录")
    args.dest.mkdir(parents=True, exist_ok=True)
    for run in ("bf16", "mxfp8"):
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w") as tar:
            for path, data in tensor_members(run):
                member = tarfile.TarInfo(name=path)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        data = compress(tar_buf.getvalue())
        midpoint = len(data)//2
        for i, part in enumerate((data[:midpoint], data[midpoint:])):
            (args.dest / f"{run}.tar.zst.part{i:04}").write_bytes(part)
    (args.dest / "SYNTHETIC_DEMO.txt").write_text(
        "合成数据，仅供功能验证。step 1/15、rank 0/1、layer 0/1。\n"
        "BF16 可表示的值保存在 float32 NPY/NPZ 内；attn.wo 是 E4M3FN+E8M0 真编码样例，"
        "对应参考的误差应为零。ffn.experts.3.w1 激活行的 token 顺序冲突。attn.wk 权重仅在 BF16 侧。\n",
        encoding="utf-8")
    print(f"合成样例已生成：{args.dest.resolve()}")


if __name__ == "__main__":
    main()
