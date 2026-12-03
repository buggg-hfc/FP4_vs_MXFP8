# B200 OLMoE 预训练与逐坐标 dW 有符号误差

面向原四卡 OLMoE-1B-7B-0924 实验。BF16 主轨迹在训练中同时回放 MXFP8、HiF4 3MM、NVINT4 3MM、NVFP4 3MM。默认采第 1、64、128、…、3,072 步，共 49 个观测点；每个采样步使用参数更新前的第一个 microbatch。保存最新的完整累计矩阵，以及每个采样步、每个已观测张量的统计历史。

## dW 的主结果

同一个 `rank × 候选格式 × 层 × 专家（如适用）× 投影` 对应独立矩阵。每个采样步，用相同 BF16 输入激活和上游梯度，得到本地权重梯度参考 R 和候选 Y。方向与原训练代码一致，局部 dW 的形状为 [输出通道, 输入通道]，在梯度通信、裁剪及优化器更新之前观测；梯度的尺度沿用原 DeepSpeed backward。

```text
D_t[i,j] = Y_t[i,j] − R_t[i,j]
S_t[i,j] = S_prev[i,j] + D_t[i,j]
```

**主要看 S，即 sum_delta.npy。** 训练时在最终 GEMM 输出转回 BF16 之前按 FP32 相减，再默认用 FP64 逐坐标沿时间求和。空间统计在已经更新的 S 上计算。均值保留符号；最小值和最大值使用原始有符号值；RMS 为 sqrt(mean(S²))；总体标准差为 sqrt(mean((S−mean(S))²))。可另读逐坐标时间均值 `E_delta.npy = S / 有效观测次数`。

例如，两步误差矩阵分别为 [[1,−1],[2,−2]] 与 [[3,−3],[−2,2]]，其累计矩阵为 [[4,−4],[0,0]]。两次不同位置的正负误差在矩阵里仍然可见。该矩阵的空间均值为 0、最小值 −4、最大值 4、RMS 和总体标准差均为 √8。

默认采层 0、7、15，专家 0、21、42、63；每层包括 q/k/v/o 和所选专家的 up/gate/down。所有入选矩阵的**全部坐标**参与时间累计。每调用 4,096 个坐标的上限仅用于 SFT v2 原有的采样误差和 dW 分位段等指标。不同 rank 的局部 dW 分别保存。专家某步未收到 token 时保留此前累计值，并在历史记录标出本步未观测。对于此前从未观测的专家张量，记录从首次有效观测开始。

## 运行

从仓库根目录进入 `olmoe/pretraining/olmoe_native_temporal`。示例沿用已有数据盘、打包语料和 Python 环境。

```bash
export OLMOE_WORK="/mnt/olmoe-b200/$(id -un)/olmoe-work"
export PYTHON_BIN="$OLMOE_WORK/envs/olmoe-b200/bin/python"
# 替换为本次分配的四张 B200。
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash run_native.sh train bf16
bash run_native.sh report
```

默认使用原数据集 `$OLMOE_WORK/data/olmoe-mix-0924-100663296-131072`。原配置为 seed 6198、3,072 步、序列长度 4,096、global batch 8、每 rank 的 micro batch 1，故一条训练更新含两个 microbatch，本次局部算子探针覆盖其中第一个。新运行写入 `$OLMOE_WORK/runs/olmoe0924-native-mix-100663296-temporal-v3/seed6198/bf16`，同一命令可从最新有效 checkpoint 续训。需要在正式权重规模上先试 1 步时使用 `STOP_AFTER=1 bash run_native.sh train bf16`，接着用普通 train 命令续训。

若要候选自己训练后的 CE/PPL、W 直方图 KL 及 next-token KL，使用 `bash run_native.sh all` 顺序跑五条轨迹；已完成的同名新轨迹会按 checkpoint 继续或跳过。只要同一组 BF16 权重、激活和路由上的四候选算子误差，运行上面的 `train bf16` 即可。旧 BF16 的第 3,072 步 checkpoint 仅能支撑终点回放，历史 49 点逐坐标累计需要开启本采集器的新轨迹。


## 八卡启动与依赖检查

沿用原 B200 环境，设置 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，即可按上面的命令运行。默认 global batch 8、每卡 micro batch 1，此时每步梯度累积 1 次。四卡训练时为 2 次。八卡仍采 49 个更新步。各 rank 的误差矩阵分别保存，八卡磁盘预算应按八份 rank 数据计算。

可先执行 `bash run_native.sh imports` 做一次单进程验证。训练命令也会自动执行该检查。Pydantic 构造 DeepSpeed 的 ZeRO 配置时，若遇到 `typing_inspection.typing_objects.DEPRECATED_ALIASES_IDS` 缺失，启动器会从附带的上游 v0.4.5 源码重新导入，并将相同路径传给所有 torchrun worker；必要时提供兼容的 typing-extensions。兼容路径仅在本次命令中生效，支持离线节点。其他导入错误会保留 traceback。

如同一 seed 和实验名下已保存另一种卡数的 checkpoint，可为新轨迹设置 `export RUN_NAME=olmoe0924-native-mix-100663296-8gpu`，训练及报告使用同一变量。训练成功后再出报告可用 `bash run_native.sh train bf16 && bash run_native.sh report`。

## 查看累计矩阵和曲线

```bash
ROOT="$OLMOE_WORK/runs/olmoe0924-native-mix-100663296-temporal-v3/seed6198"
BF="$ROOT/bf16"

# 所有已观测 dW 的 49 个采样点。读取 checkpoint 内保存的前缀统计。
"$PYTHON_BIN" temporal_report.py --run "$BF" --direction wgrad --out "$ROOT/dW_cumulative.xlsx"

# 对一个具体的投影画出四种方案各自的空间均值、最大值、最小值、RMS、总体标准差。
"$PYTHON_BIN" plot_temporal.py "$ROOT/dW_cumulative.xlsx" --rank 0 --layer 0 \
  --module q_proj --direction wgrad --quantity sum --out "$ROOT/q_proj_dW_sum.svg"

# 导出单个最新完整矩阵及诊断表。--export-dir 指定新目录。
"$PYTHON_BIN" temporal_report.py --run "$BF" --scheme hif4_thr_3mm --rank 0 \
  --layer 0 --module q_proj --direction wgrad --export-dir "$ROOT/q_proj_dW_export" \
  --out "$ROOT/q_proj_dW_export.xlsx"
```

这个例子生成 `q_proj_dW_export/rank-00000/hif4_thr_3mm/L000/attention/q_proj/wgrad/sum_delta.npy`。目录下另含逐坐标时间均值及按行广播的有效观测计数。导出工作簿还会列出有符号最小值、最大值对应的行列（从 0 开始）。查看专家时，例如选 `--layer 7 --expert 21 --module down_proj --direction wgrad`。

也可以直接映射 checkpoint 中的完整张量，只读取感兴趣的位置。

```bash
"$PYTHON_BIN" - "$BF" <<'PY'
import sys
from temporal_report import load_time_tensor

s = load_time_tensor(sys.argv[1], scheme="hif4_thr_3mm", rank=0, layer=0,
                     module="q_proj", direction="wgrad", kind="sum")
print(s.shape, s.dtype)
print(s[:3, :5])
PY
```

同一表里的“时间和张量”是上面的 S，“时间均值张量”是逐坐标 S/N。一个张量在所有采样点的记录都有明确的模块名和 rank 标识。默认留存最近一份完整 checkpoint；它包含最近累计矩阵及截至该点的摘要历史。第 3,072 步结束后可以查看全部 49 点的统计曲线，完整矩阵按最近 checkpoint 提取。

## 与 SFT v2 对照的数据

| 指标 | 工作簿及口径 |
|---|---|
| dW 全张量随时间的有符号累计 | `dW_cumulative.xlsx`，优先看“时间和张量”五项统计和实际 `sum_delta.npy` |
| 本步 GEMM 的 ULP、绝对/相对误差、方差留存、五类符号 | `diagnostics.xlsx`，保留总体、方向和投影分组 |
| dW 按 BF16 参考幅值的五分段有符号偏差 | `diagnostics.xlsx`，按 SFT v2 口径对段内采样坐标汇总，列名注明 SFT |
| 完整输出的 α 和正交相对 L2 | `diagnostics.xlsx`，每个已观测 rank/GEMM 分别计算；累计沿用 SFT v2 有效张量及有效步的等权规则 |
| 训练/验证 CE/PPL、router aux/Z loss、配对 KL | `diagnostics.xlsx`，整模型指标来自该训练轨迹。权重和 next-token 的跨方案 KL 需要同条件的候选快照 |

前向与 dX 也保留逐坐标时间累计。注意力输出按本地展平的序列位置和通道对齐；专家输出按本 rank 的路由行序号和通道对齐。不同训练步的同一行可能属于不同 token；一个行槽只在实际出现时增长观测次数。dW 两个轴则始终对应同一组权重坐标。

## 空间及验证

四卡、四个 shadow、三层、每层四个专家，若每个专家在每 rank 的最大负载约为 512 行，FP64 一套累计矩阵约 45.75 GiB，其中 dW 约 15 GiB。实际磁盘随专家负载变化。训练继续写入已被 checkpoint 引用的矩阵时，旧 checkpoint 与新的工作状态可能同时占用接近两套空间，另需模型及优化器分片空间。默认保存最新一套完整张量和每个已采样前缀的小型统计记录。新实验设置 `TEMPORAL_DTYPE=float32` 可减半累计和文件大小，时间求和使用相应的 FP32 精度。

本包的回归测试可在 NumPy 环境用 `python -m unittest discover -s tests` 运行。已在 CPU 验证逐坐标合并、前缀统计、checkpoint 恢复、报表和曲线。实际 B200/NCCL/ZeRO-3 的耗时和峰值资源占用尚需在训练机测量。
