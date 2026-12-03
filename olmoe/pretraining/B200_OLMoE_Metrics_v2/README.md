# B200 OLMoE 预训练数值诊断

适用本次 OLMoE-1B-7B-0924 原生 BF16、四卡 ZeRO-3、seed 6198、3,072 步运行。以下命令在解压后的工具目录执行。各子命令独立，按需要选择。

| 目的 | 命令 | 资源 | 默认结果 |
|---|---|---|---|
| 导出 BF16 历史轨迹上的实测数据 | `bash analyze.sh history` | CPU | `$REPORT_DIR/bf16_history.xlsx` |
| 导出原工程的多格式对照 | `bash analyze.sh native-report` | CPU，使用原训练环境 | `$SEED_DIR/diagnostics.xlsx`、`diagnostics.html`、`diagnostics_overall.csv` |
| 检查终点权重、数据与采样配置 | `bash analyze.sh check` | CPU | 终端显示 checkpoint、采样配置及代码指纹 |
| 在最终权重和同一组 BF16 操作数上比较四种候选 | `bash analyze.sh replay` | 原拓扑的四张 B200，一次前向和反向 | `$REPLAY_OUT/diagnostics.xlsx`、各候选逐步压缩记录 |
| 查看终点回放的交互图册 | `bash analyze.sh plot-replay` | CPU | `$REPLAY_OUT/plots/index.html` |

## 直接运行

```bash
bash analyze.sh history
bash analyze.sh native-report
```

默认沿用上一轮的目录配置。若训练目录属于另一用户名或已迁移，可以先覆盖以下变量。

```bash
export OLMOE_WORK="/mnt/olmoe-b200/$(id -un)/olmoe-work"
export OLMOE_CODE="$(cd ../olmoe_native && pwd -P)"
export PYTHON_BIN="$OLMOE_WORK/envs/olmoe-b200/bin/python"
export BF_RUN="$OLMOE_WORK/runs/olmoe0924-native-mix-100663296/seed6198/bf16"
export REPORT_DIR="$OLMOE_WORK/reports/olmoe0924-native-mix-100663296/seed6198"
```

`SEED_DIR` 在上表指 `BF_RUN` 的父目录。原项目按这个目录的各直接子目录查找 BF16 和其他训练格式；只要 BF16 已提交就能先生成报表。后续有其他格式完成同一步采样时，重跑 `native-report` 即可更新对照。该命令将更新原项目在 seed 目录下的同名报表。

## 历史数据怎么读

- **训练和验证**。分别查看 `训练逐步`、`验证逐步`。训练 PPL 为 exp(mean_ce)，训练总损失还包含路由辅助项和 Z loss。本轮每次更新 32,768 个预测目标。判断收敛或比较格式时，使用同一验证集、同一步和相同评测口径的 CE/PPL。
- **算子参考值**。`GEMM参考分布` 按采样步、七类投影和计算方向列出参考均值、总体标准差、RMS、零值率、样本数、调用数和能量占比。从每个 GEMM 的 BF16 操作数得到 FP32 输出，在最终写回 BF16 之前采样。前向是线性层的 GEMM 输出 Y，dgrad 是该层输入梯度 dX，wgrad 是单个 rank、单个 microbatch 的局部 dW。原生 v1 记录已将同族的层、专家和 rank 合并。
- **幅值分段**。前向与 dX 有 0–10%、10–30%、30–50%、50–70%、70–100% 五段；dW 在原生 v1 中只有整体。各段按每次 GEMM 的入样坐标在该次调用内的 |参考值| 排名。例如看 70–100% 段的平方和占比，即可判断幅值最大的 30% 入样坐标承载了多少输出能量。各次调用的排名门槛可不同。现有摘要不含逐坐标值、极值或输入 A、上游梯度 dY 的逐通道离群点位置。
- **KL 快照**。`预测分布逐步` 和 `预测分布逐位置` 从已保存的固定验证位置、完整词表分布求熵及最大 token 概率。`W抽样直方图` 列出每个权重族的分箱计数。做 KL(BF16 ∥ 候选) 需要同协议、同一步的候选快照，可在原工程 `KL_逐步` 表查看匹配状态。BF16 自比的 KL 为 0。
- **覆盖**。`说明与覆盖` 汇报已提交进度、实际日志行数、观测步、缺失步和采样参数。历史曲线只在落盘步有算子点。原生 BF16 探针直接用同一份输出做参考与估计，故非空分组的误差为 0，有非零参考方差的组方差留存率为 1。

## 在第 3,072 步的最终权重上回放候选格式

```bash
bash analyze.sh check
# 将设备号替换为分配给本次回放的四张空闲 B200
CUDA_VISIBLE_DEVICES=0,1,2,3 bash analyze.sh replay
bash analyze.sh plot-replay
```

默认读取原生训练项目的模型与量化代码、原始 `train.bin`、`run.json` 和最新完整 ZeRO-3 checkpoint。数据目录有变可设 `DATA_DIR`。默认结果目录为 `$REPORT_DIR/post_update_$(cat "$BF_RUN/checkpoints/latest")`。重复回放或变更候选时，可把 `REPLAY_OUT` 指向新目录，并以同一设置绘图。

四个候选为 `mxfp8_train`、`hif4_thr_3mm`、`nvint4_dy_ts_ue5m3_3mm`、`nvfp4_dy_ts_ue5m3_3mm`。只比较 HiF4 与 MXFP8 可在 replay 后加 `--schemes hif4_thr_3mm mxfp8_train`。各方案使用 BF16 轨迹的同一组激活、权重、上游梯度和路由。影子 GEMM 的输出用于统计，主前向和反向继续沿 BF16 计算。

此次复用第 3,072 次更新的第一个训练 microbatch，每 rank 1 条长度 4,096 的序列，四卡共 16,384 个预测目标，首个全局预测偏移为 100,630,528。权重已包含第 3,072 次参数更新。运行恢复训练时的损失函数和梯度累积缩放，只做前向、反向和统计，共执行 0 次优化器更新。工作簿的步数表示权重版本。历史采样用的是更新前权重，两者应分别展示。

从 `诊断配置` 读取层、专家和采样种子。封装命令默认采用 SFT v2 的每次 GEMM 至多 4,096 个坐标；附加 `--max-elements 1024` 可切换为原生项目的默认上限。完整张量指标不受这个上限影响。

| SFT v2 工作表 | 数值口径 |
|---|---|
| 误差_逐步、GEMM分类_逐步 | BF16 ULP、参考非零处的相对绝对误差、绝对误差、方差留存率、E[Δ]，其中 Δ = 候选输出 − BF16 参考输出 |
| 符号_逐步 | 以参考非零点为分母，统计同号缩小、同号相等、同号放大、清零、翻号；另计参考零值及零变非零 |
| 偏差_累积 | 累计误差和除以累计入样坐标数 |
| dW分段_逐步、dW分段_累计 | 按层、专家、投影分组，局部 dW 入样坐标按参考绝对值划分五段，另给 all，各段按坐标数汇总有符号偏差 |
| 张量指标_逐步、张量指标_累计 | 每个 rank 的完整输出分别计算 α = ⟨Y,R⟩ / ‖R‖² 和正交相对 L2 = ‖Y−αR‖ / ‖R‖；分组内先对当步有效张量等权，再对有效步等权 |

终点工作簿只有一个观测步，其累计值只覆盖这次回放。跨格式训练 CE/PPL、训练后权重 KL 或同格式推理的 next-token KL 需要各候选自己的运行和快照。

## 把历史数据交给另一台机器分析

可直接传回 `bf16_history.xlsx`。如需复核原始历史数据，可以打包轻量文件。

```bash
BF_RUN="${BF_RUN:-/mnt/olmoe-b200/$(id -un)/olmoe-work/runs/olmoe0924-native-mix-100663296/seed6198/bf16}"
tag=$(cat "$BF_RUN/checkpoints/latest")
tar -C "$BF_RUN" -czf bf16_3072_diagnostics.tar.gz \
  run.json diagnostic_config.json metrics.jsonl evaluation.jsonl \
  diagnostics/steps diagnostic_kl checkpoints/latest "checkpoints/$tag/committed.json"
```

在另一台装有 NumPy 和 openpyxl 的机器上，将压缩包解到空目录，再运行 `python bf16_history.py --metadata-only --run 解压目录 --out bf16_history.xlsx`。此模式核对 run 身份、提交标记与已提供数据的一致性；工作簿会记录实际核验的分片数量。

## 如需 49 个更新前采样点的完整 SFT v2 曲线

这个选项会从相同随机种子重新进行一次 BF16 预训练，采样时直接在该次运行的前向及反向操作数上运行四个候选。只有需要完整的跨步曲线时才运行本节。它使用新的实验名 `olmoe0924-native-mix-100663296-sftmetrics-v2`，消耗一次完整预训练及 shadow 的 GPU 时间，并单独保存 checkpoint。数据、训练超参数、模型配置以及基础训练代码会与原 run 核对；逐步 CE、验证曲线可用于检查两次训练的一致程度。重训所得数据在报告中应标注为独立重复实验。

```bash
export OLMOE_WORK="/mnt/olmoe-b200/$(id -un)/olmoe-work"
export OLMOE_CODE="${OLMOE_CODE:-$(cd ../olmoe_native && pwd -P)}"
export PYTHON_BIN="$OLMOE_WORK/envs/olmoe-b200/bin/python"
NEW_CODE="$HOME/olmoe_native_metrics_v2"
NEW_SEED="$OLMOE_WORK/runs/olmoe0924-native-mix-100663296-sftmetrics-v2/seed6198"
"$PYTHON_BIN" prepare_trajectory.py --code "$OLMOE_CODE" --dest "$NEW_CODE"
export TRAIN_SEED=6198 GLOBAL_BATCH=8 MICRO_BATCH=1 SEQ_LEN=4096 STEPS=3072 VALID_TOKENS=131072
export CORPUS=olmoe-mix-0924 SCHEDULE=pilot OPTIMIZER_OFFLOAD=none
export DATA_DIR="$OLMOE_WORK/data/olmoe-mix-0924-100663296-131072"
# 将设备号替换为已分配的四张卡。以下 train 命令会执行整轮训练。
CUDA_VISIBLE_DEVICES=0,1,2,3 bash "$NEW_CODE/run_native.sh" train bf16
bash "$NEW_CODE/run_native.sh" report
"$PYTHON_BIN" plot_pretrain.py "$NEW_SEED/diagnostics.xlsx" --trajectory shadow --by-module --out "$NEW_SEED/plots"
```

代码准备只需一次，要求系统中有 `patch` 命令。若想先检查第一个真实采样点，给 train 命令加 `STOP_AFTER=1`；之后去掉该变量，用同一代码和目录运行相同命令即可续训。训练默认在步 1 和 64 的各个倍数采样，以跑满 3,072 步计共 49 点。

## 验证范围

用原生写入器产生的小型数据校验了历史 Excel 的均值、RMS、分段能量占比、预测熵与权重分箱。用合成对照记录验证了 SFT v2 的工作簿、交互图册、完整 checkpoint 的识别、检查不完整分片和独立重训报告的跨步累计。工具未在本次实际 B200 权重和数据上运行。
