"""Check the V100 training environment before allocating OLMoE weights."""
import argparse
import importlib.metadata
import os
import shutil
import socket
import subprocess
import sys
from datetime import timedelta
from pathlib import Path


GIB = 1024 ** 3


def host_storage(work_dir):
    parent = work_dir.expanduser().resolve()
    while not parent.exists():
        parent = parent.parent
    print(f"目标盘 {parent}  可用 {shutil.disk_usage(parent).free / GIB:.1f} GiB")
    info = Path("/proc/meminfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                print(f"当前主机 MemAvailable {int(line.split()[1]) / 1024 ** 2:.1f} GiB")
                break


def versions(torch):
    print(f"解释器 {sys.executable}  Python {sys.version.split()[0]}")
    print(f"PyTorch {torch.__version__}  CUDA 构建 {torch.version.cuda}")
    for package in ("transformers", "deepspeed", "accelerate", "numpy", "ninja"):
        try:
            print(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"{package} 未安装")
    if sys.version_info[:2] != (3, 10):
        print("部署参考使用 Python 3.10；请确认当前解释器属于本实验环境。")
    if str(torch.__version__).split("+")[0] != "2.8.0" or torch.version.cuda != "12.6":
        print("当前 PyTorch 构建与服务器已验证过的 2.8.0+cu126 不同。")
    print(f"C++ {shutil.which('c++')}  ninja {shutil.which('ninja')}  nvcc {shutil.which('nvcc')}")
    print(f"CUDA_HOME {os.environ.get('CUDA_HOME', '(自动检测)')}  "
          f"TORCH_EXTENSIONS_DIR {os.environ.get('TORCH_EXTENSIONS_DIR', '(默认缓存)')}")
    if shutil.which("nvidia-smi"):
        try:
            driver = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
                timeout=15, capture_output=True, text=True, check=False,
            )
            print(driver.stdout.strip() or driver.stderr.strip())
        except subprocess.TimeoutExpired:
            print("nvidia-smi 查询超时；继续执行 CUDA 实测。")


def check_packages():
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from deepspeed.ops.adam import DeepSpeedCPUAdam
    from deepspeed.utils import set_z3_leaf_modules

    # Importing these checks their runtime dependencies without building any ops.
    print(f"已导入 {OlmoeConfig.__name__}、{OlmoeForCausalLM.__name__}、"
          f"{DeepSpeedCPUAdam.__name__}、{set_z3_leaf_modules.__name__}")
    for package, pin in (("transformers", "4.51.3"), ("deepspeed", "0.17.6")):
        actual = importlib.metadata.version(package)
        if actual != pin:
            raise RuntimeError(f"当前 {package}={actual}，此启动包适配 {pin}。请核对实验环境。")


def check_gpu(torch, local_rank):
    if not torch.cuda.is_available():
        raise RuntimeError("当前解释器无法访问 CUDA。请核对 GPU 分配和 PyTorch wheel。")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    prop = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    print(f"{socket.gethostname()} GPU {local_rank}  {prop.name}  sm_{prop.major}{prop.minor}  "
          f"可用 {free/GIB:.2f}/{total/GIB:.2f} GiB", flush=True)
    if prop.major == 7 and prop.minor == 0 and "sm_70" not in torch.cuda.get_arch_list():
        raise RuntimeError(f"PyTorch wheel 未列出 sm_70。已编译架构 {torch.cuda.get_arch_list()}")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    # All four values differ from their exact BF16 representations.
    x = torch.tensor([[1.001, 2.002], [3.003, 5.005]], dtype=torch.float32, device=device)
    a = x.to(torch.bfloat16).to(torch.float32)
    actual = a @ a.T
    expected = torch.tensor([[5, 13], [13, 34]], dtype=torch.float32, device=device)
    if not torch.equal(actual, expected):
        raise RuntimeError("BF16 舍入与 FP32 GEMM 检查异常。")
    return device


def cpu_adam_step(torch):
    from deepspeed.ops.adam import DeepSpeedCPUAdam
    value = torch.nn.Parameter(torch.ones(32, dtype=torch.float32, device="cpu"))
    optimizer = DeepSpeedCPUAdam([value], adamw_mode=True, lr=1e-2, weight_decay=0.0)
    value.grad = torch.ones_like(value)
    optimizer.step()
    if not torch.allclose(value.detach(), torch.full_like(value, 0.99), rtol=0, atol=1e-5):
        raise RuntimeError("CPUAdam 首步数值检查失败。")
    print("CPUAdam 已在主机上完成 FP32 参数更新。")


def collectives(torch, device, expected):
    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != expected:
        raise RuntimeError(f"WORLD_SIZE={world}，本次预期 {expected}。请用 torchrun 启动所有进程。")
    if not dist.is_nccl_available():
        raise RuntimeError("当前 PyTorch 没有 NCCL 后端。")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    try:
        rank = dist.get_rank()
        src = torch.tensor([float(rank + 1)], device=device)
        allr = src.clone()
        dist.all_reduce(allr)
        gathered = src.new_empty(world)
        dist.all_gather_into_tensor(gathered, src)
        reduced = src.new_empty(1)
        dist.reduce_scatter_tensor(reduced, src.repeat(world))
        total = world * (world + 1) // 2
        if allr.item() != total or reduced.item() != total or gathered.tolist() != list(range(1, world + 1)):
            raise RuntimeError("NCCL collective 数值检查失败。")
        if rank == 0:
            print(f"NCCL {torch.cuda.nccl.version()}，{world} 卡 all-reduce / all-gather / reduce-scatter 通过。")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path.cwd(), help="显示训练输出盘的剩余空间")
    parser.add_argument("--cpu-adam", action="store_true", help="单进程编译或加载 CPUAdam 并实测一次参数更新")
    parser.add_argument("--collective", action="store_true", help="由 torchrun 启动，验证三种 NCCL 集合通信")
    parser.add_argument("--expected-gpus", type=int, default=8, help="集体通信预期进程数")
    args = parser.parse_args()
    if args.cpu_adam and (args.collective or int(os.environ.get("WORLD_SIZE", 1)) > 1):
        parser.error("--cpu-adam 请先以单进程运行，完成后再单独运行 --collective")
    import torch
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        versions(torch)
        host_storage(args.work_dir)
        print(f"可见 GPU 数 {torch.cuda.device_count()}，wheel 支持 {torch.cuda.get_arch_list()}", flush=True)
    device = check_gpu(torch, int(os.environ.get("LOCAL_RANK", 0)))
    if args.collective:
        collectives(torch, device, args.expected_gpus)
    else:
        check_packages()
        if args.cpu_adam:
            cpu_adam_step(torch)
    if rank == 0:
        print("PASS")


if __name__ == "__main__":
    main()
