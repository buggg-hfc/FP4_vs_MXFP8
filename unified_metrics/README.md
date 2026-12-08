# BF16 写回后的算子指标

这套报告比较 OLMoE 预训练、OLMoE SFT 和 DeepSeek 回放中的四种候选格式。每份报告只覆盖一个实验、一个种子和一类训练轨迹。BF16 作为共同输入回放的参考。两张表和全部算子图都从双方分别舍入到 BF16 后的值计算。代码依赖 Python 3.10+、NumPy 和 openpyxl；采集需各实验的 PyTorch 环境。

## 从服务器已有 DeepSeek 分卷生成

从仓库根目录运行。将 RUN 设为含 configuration.json 的 V4 目录。使用 ULP 修复交接脚本时，最终结果写在带有后缀 `_fast_ulpfix` 的目录。回放沿用它的采集范围，顺序读取 BF16 分卷，以 FP32 在 V100 上模拟四种格式。首次运行自动验证 CPU/GPU 量化实现、写回统计和真实裁剪样本。限量试跑请给不同范围分别指定 --out。

```bash
RUN=/data/lz/jia_austin_data/deepseek_bf16_pseudoquant_gpu_fast_ulpfix
python3 -u deepseek/pseudoquant/replay_applied.py --run "$RUN" \
  --device cuda --gpus 0,1,2,3,4,5,6,7 --workers 8 --blas-threads 6
python3 -m unified_metrics --input "$RUN/applied_metrics" --out "$RUN/report/applied_bf16"
```

如果 `--run` 在启动时报告签名或配方不匹配，先[核对所选作业和分卷](../deepseek/pseudoquant/README.md#核对原作业目录)。

进度见 `$RUN/applied_metrics/summary.json`。重复同一采集命令会跳过已校验的完整位置，补算缺失或损坏的位置。没有旧回放目录时，用 `--root "$CAPTURE" --out "$OUT"` 指定含 FINAL_REPORT.json 的原始采集和新输出。已有指标摘要中的均值不能反推出正 ULP 的对数和、精确的四段边界或写回后的逐坐标时间和，这些量需从原操作数重算。

## OLMoE 训练、恢复和终点回放

沿用各项目的数据、环境、硬件和步数配置。完整轨迹用新的运行名采集；已有训练断点只能采到恢复点之后实际执行的训练步。仅在一个最终 checkpoint 上回放只能生成该观测点。只训练 BF16 主轨迹并开启共同输入回放，可同时得到四种候选的算子误差。四种格式各自真实训练的 loss/PPL 和模型级 KL 另从相应日志导入。

```bash
RUN_NAME=olmoe_pretrain_applied bash olmoe/run_applied.sh pretrain train bf16
RUN_NAME=olmoe_sft_applied SHADOW=1 bash olmoe/run_applied.sh sft train bf16 0,1
```

上述为两种实验各自的采集入口。B200 已有完整 BF16 checkpoint 时，设置与原实验对应的 BF_RUN 和 OLMOE_CODE，另指定新的 REPLAY_OUT，使用 `bash olmoe/run_applied.sh endpoint replay`。三个入口与运行目录的完整示例见 [OLMoE 采集指南](../olmoe/applied/README.md)。硬件和模型配置见 [预训练](../olmoe/pretraining/README.md) 和 [SFT](../olmoe/sft/README.md)。设置 TRAIN_RUN 为实际那条轨迹的训练输出目录，含 run.json、checkpoints 及新生成的 applied_bf16：

```bash
python3 -m unified_metrics --input "$TRAIN_RUN/applied_bf16" --out "$TRAIN_RUN/report_applied" \
  --curves "$TRAIN_RUN" --trajectory shared_bf16
```

若用独立的验证 summary.csv 或 diagnostics.xlsx，把 --curves 指向对应文件。终点回放的 --input 用 "$REPLAY_OUT/applied_bf16"，轨迹选 endpoint_bf16。要合并同实验、同种子的四个候选各自训练记录，可重复传 --input 并选 --trajectory own。

## 产物和筛选

| 文件 | 内容 |
|---|---|
| operator_metrics.xlsx | 第一张工作表含总体、前向 Y、局部权重梯度 dW 和输入梯度 dA（dX）。第二张表仅含 dW 的四个参考幅值百分位段。每一组各列出四种格式。 |
| operator_metrics.csv、dw_bands.csv | 两张工作表对应的全精度数值。比例以 0 至 1 记录，xlsx 中用百分比显示。 |
| index.html、figures/ | 离线图册和独立 SVG。每个组件及所有组件合并结果各有四个输出类别 × 11 个指标、四个幅值段 × 11 个指标的柱状图。另有已采集的 dW 时间和曲线。 |
| 模型级曲线 | 从 --curves 导入原始实测的训练 loss、CE/PPL、验证 CE/PPL，以及实际观测的权重直方图 KL 和下一 token 预测 KL。DeepSeek 只有百分比 loss 偏差时无法据此绘制绝对 loss/PPL。 |

图中的紫色虚线标出候选与 BF16 完全一致时的参考值。方差留存率、同号相等率的基线是 100%，信号保留系数 α 的基线是 1。其余有定义的误差与符号指标、dW 时间和及 KL 的基线是 0。ULP 几何均值只统计正误差，完全一致时没有样本。若基线距四种方案的数值较远，图中用断轴单独标出基线，保留局部刻度。

报告目标应为新目录或空目录。可用 --components、--layers、--ranks、--experts、--microbatches、--steps、--schemes 选择多个值（逗号分隔），用 --pooled-only 仅生成合并图表。--steps 对普通表表示合并所选步的观测。对时间和曲线，它筛选要显示的采样步，历史累计仍包括输入中早于这些步的实际更新。模型级曲线按各自的轨迹和种子标记，其观测范围为整个模型。

## 计算口径

令 R、Q 分别为参考与候选同坐标输出经 BF16 最近偶数舍入后的数值。3MM 的三项乘积先在 FP32 中相加，再舍入。普通指标使用两端均有限的配对坐标。总体合并选中的 Y、dW、dA 全部有效坐标，并从合并的计数、矩和能量计算结果。

| 指标 | 定义 |
|---|---|
| ULP 几何均值 | u = abs(Q−R) / ULP_BF16(R)，只对 u>0 计算 exp(mean(log(u)))。全部误差为零时留空，附正误差和零误差数。参考为零或次正规数时，间距取 2⁻¹³³。 |
| 相对误差均值、绝对误差均值 | 分别为参考非零位置的 mean(abs(Q−R)/abs(R)) 和全部有效配对的 mean(abs(Q−R))。 |
| 方差留存率 | Var(Q)/Var(R)，使用总体中心矩。 |
| 信号保留系数、正交 L2 误差 | α = ⟨R,Q⟩/⟨R,R⟩；正交相对 L2 为 ‖Q−αR‖₂/‖R‖₂。两项均在该报告组内统一计算。 |
| 异号、置零、同号放大、同号缩小、同号相等率 | 各自计数除以参考非零配对数。双方均非零时比较符号，同号时比较绝对值。相等要求写回后数值精确相等。 |

对每个本地 dW 张量，按 **写回后有限参考值的绝对值**稳定排序，使用其全体坐标。切点为 floor(10%×N)、floor(30%×N)、floor(70%×N)。相同幅值按原张量逻辑行优先坐标决定先后。各张量分好段后，在同名段内跨层、专家、rank 或步汇总。幅值段包含参考零，所有以参考非零数为分母的指标在计算时独立排除参考零。分母为零或没有适用样本时留空。

对每个 rank、层、投影、专家、候选格式和固定参数坐标，沿实际采样步累计 S=Σ(Q−R)。差值与累计均在 FP64 中计算。每个报告采样步取各张量截至该步的最新累计值，再按坐标数合并统计有符号均值、最小、最大、RMS 和总体标准差。专家本步未激活时沿用上一次的累计值，首次观测时才纳入统计。若后续前缀表明某张量已有更新但缺少该步摘要，相应的合并点留空，并在“实验与筛选范围”记录缺失位置。训练日志和 KL 使用原实验的实测定义。
