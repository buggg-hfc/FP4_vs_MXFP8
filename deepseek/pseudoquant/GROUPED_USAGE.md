# 合并全部组件，分前向 Y、dW、dY 导出

## 读取现有结果

```bash
cd /data/lz/jia_austin_data
unzip -oq DeepSeek_grouped_Y_dW_dY.zip
RUN=/data/lz/jia_austin_data/deepseek_bf16_pseudoquant_gpu_fast_ulpfix
python3 -u deepseek_grouped/export_grouped.py --run "$RUN"
```

默认纳入所有已成功提交的层、rank、组件、专家和被采集的 microbatch，跨位置按元素数、能量、中心矩或原始直方图计数合并。可选 `--layers`、`--ranks`、`--components`、`--steps`、`--schemes`（均为逗号分隔）。使用 `--out` 可指定导出目录。CPU 导出使用 Python 标准库，读取已提交的位置检查点及图表；也支持复制出来的 report/records.jsonl 与 charts/。独立报告需要原 configuration.json 和补算检查点才能匹配完整分段。在已有范围上重做筛选时，可指定另一个输出目录保留两次结果。

输出目录为 `$RUN/report/grouped_Y_dW_dY`，CSV 使用带 BOM 的 UTF-8 编码。

| 文件 | 内容 |
|---|---|
| metrics.csv | 各方案的全组件单步误差和所有所选采集步合并的误差。step=all 是选中坐标在样本维度上的合并。包含元素数、MAE、MSE、RMSE、相对 L2、有符号误差、相对/ULP、符号五类、方差留存率和 KL 等；ref_mean/std/rms 与 candidate_mean/std/rms 为对应有效总体的参考与方案统计量。location_median 前缀表示各张量的采样分位数再取张量等权中位数。 |
| bands.csv | 对应组的七个尺度段、五个排名段。legacy_records 与 full_records 为旧图表和完整补算覆盖的配对记录数，pair_records 为总记录数。完整补算字段仅在 full_records == pair_records 后填入。部分指标在空段、零分母等条件下也会留空。 |
| dW_temporal.csv | 沿采集步对同位置 dW 逐坐标累加误差后，再把各组件的有效坐标合并以计算均值、最小、最大、RMS、总体标准差。sampled_steps 指明每行采用的累加前缀。step 筛选选择已有前缀的结束步。 |
| coverage.csv | 每个位置的层、rank、组件、状态，以及实际参与三组统计的配对记录数和 dW 累计记录数。每张表的 component_count、components、scope_count 列可核对具体范围。 |

| group | role、usage 和比较口径 |
|---|---|
| forward | role=Y，usage=forward。前向算子输出与 BF16 基准输出比较。 |
| dW | role=dW，usage=for_dW。权重梯度算子输出与 BF16 基准输出比较。 |
| dY | role=dY，usage=for_dX 或 for_dW。捕获的上游梯度分别按计算 dX 或 dW 时采用的矩阵布局量化，比较重建操作数和同位置的 BF16 梯度。 |

四种数值格式保留各自的 run。前向和 dW 输出各有 raw_gemm（FP32 矩阵乘结果）、applied_bf16（双方舍入到 BF16 后的比较）。dY 使用 operand 边界，quant_part=main 为主量化重建值，effective 为主分量加重建残差，适用于三种 3MM 方案。比较四个方案主分量时，对 dY 选择 main；比较加补偿的 dY 重建时，对三种 3MM 选择 effective，对 MXFP8 选择 main。同一 dY 在两种用法下单独量化，各用途、各分量独立统计。

## 补齐分段

首次导出会自动复用 `$RUN/full_bands` 内已有的单步算子输出补算，以及 `$RUN/dy_full_bands` 内已有的 dY 操作数补算。若上一版的输出补算已完成，只需补 dY，然后重新导出：

```bash
python3 -u deepseek_grouped/dy_supplement.py --run "$RUN" --device cuda --gpus 0,1,2,3,4,5,6,7 --blas-threads 6
python3 -u deepseek_grouped/export_grouped.py --run "$RUN"
```

dY 程序按需从 BF16 分卷中暂存 activation_grad.pt 到 tmpfs，重做实际主/残差操作数量化，逐条与原记录的元素数及 MAE、RMSE、最大绝对误差等核对。每个位置写一个压缩统计检查点。GPU 工作进程针对各方案先做实际 dY 裁剪的 CPU/GPU 校验。需要原回放配置、原 BF16 分卷及操作数误差记录；若原回放关闭了 operand_stats，现有文件无法导出 dY 误差。

若 Y/dW 及 dY 均需补齐，运行包内全量命令。它依次处理两类补算并导出，完成的位置可以复用。此前输出补算工具按原设计同时处理 Y、dX、dW；最终总体 CSV 只选前向 Y、dW 和 dY。

```bash
nohup bash deepseek_grouped/complete.sh "$RUN" > grouped_full.log 2>&1 < /dev/null &
tail -f grouped_full.log
```

补算期间可重复运行单独的 CPU 导出命令查看已完成的位置，或查看计算阶段的 `$RUN/full_bands/summary.json`、`$RUN/dy_full_bands/summary.json`。本包复用了 V4 发布的数值实现与完整分段生成器。
