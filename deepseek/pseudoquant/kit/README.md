# DeepSeek 小值分段误差报告

将压缩包解到 Ubuntu 的数据盘，在原来运行伪量化的 conda 环境执行。包里附有 V4 算子回放程序、分段统计程序和总体报告生成器。已经完成的回放位置是本次补算的索引。

## 运行与查看

```bash
cd /data/lz/jia_austin_data
unzip -oq DeepSeek_Full_Small_Value_Metrics.zip
export RUN_DIR=/data/lz/jia_austin_data/deepseek_bf16_pseudoquant_gpu_fast_ulpfix
nohup bash deepseek_full_bands_tool/run.sh full > full_bands.log 2>&1 < /dev/null &
tail -f full_bands.log
```

默认使用 GPU 0–7，每卡一个工作进程，每进程 6 个 CPU 线程。需要原 BF16 分卷、原结果的 configuration.json 和 checkpoints；输入路径从原配置读取。若运行目录不同，修改 RUN_DIR。分卷移到新目录时，可执行 `python3 deepseek_full_bands_tool/run_full_bands.py --help`，用 `--source` 指定新根目录。

全量命令在补算成功后自动生成总体图表。打开 `$RUN_DIR/report/overall/index.html` 点击「小值分段」。在「方向」选择合并时，Y、dX、dW 在同一方案及同一计算边界内合并。也可以选择逐方向对比、切换组件、切换采集步、比较多个指标，或导出单图 SVG。所有分段数值在同目录的 `small_values.csv`。

运行过程中可查看补算进度，或单独刷新已有报告。

```bash
cat "$RUN_DIR/full_bands/summary.json"
du -sh "$RUN_DIR/full_bands"
bash deepseek_full_bands_tool/run.sh report
```

若先在一个位置验证数值和查看效果，使用以下两条命令。稍后执行 full 时，会复用已完成的位置。建议在 subset 结束后再启动 full。

```bash
GPUS=0 bash deepseek_full_bands_tool/run.sh subset --layers 5 --ranks 5 --components attn.wq_a
bash deepseek_full_bands_tool/run.sh report --layers 5 --ranks 5 --components attn.wq_a --out "$RUN_DIR/report/overall_layer5_rank5"
```

每个位置写一个压缩统计检查点。BF16 输入按批顺序读入 tmpfs，算子输出算完即释放。中断后再执行同一条 full 命令可接着计算。若要全部指标的 PNG，可在补算结束后执行 `bash deepseek_full_bands_tool/run.sh report --png --png-metrics all`。此操作按方向、边界生成大量图片，需要 matplotlib。指定单项可用 `--png --png-metrics segment_full_rmse,rank_band_full_ulp_p999_est`。

## 分段与误差口径

表里的单步差值 Δ 取方案输出减同坐标的 BF16 参考输出，结果在 FP32 域计算。报告区分 raw_gemm（FP32 矩阵乘结果）和 applied_bf16（双方各自舍入为 BF16 后的比较）。原来的四个数值方案、方向、采集步取自原回放配置。每个补算指标提供分段数值和计算说明。

| 分段方式 | 统计样本 |
|---|---|
| 按参考尺度分为 7 段 | 对每条算子输出的有效配对计算参考总体标准差。为零时依次使用参考 RMS、1。按参考绝对值除以该尺度分组，参考零值不入段。相同段内所有有效非零参考坐标参与统计。 |
| 按参考绝对值排名分为 5 段 | 各张量沿用原配置确定性均匀采样，按参考绝对值稳定排序，百分位边界为 0、10、30、50、70、100。包含参考零值；本次回放每条输出最多取 131072 个有效配对。 |

每种分段有 117 个补算字段，包括统计量本身、分位数估计与上下界、适用分母和计数。

| 类别 | 指标 |
|---|---|
| 误差幅值和偏移 | MAE、MSE、RMSE、最大绝对误差、绝对误差总和、有符号误差和、均值、最小值、最大值、总体标准差、均值 / RMSE、偏度、峰度与超额峰度 |
| 相对误差与 ULP | 整体相对 L2、逐元素平均和最大相对误差、平均和最大 BF16 ULP 误差 |
| 尾部 | 对绝对误差、相对误差、ULP 分别给出 P50、P90、P99、P99.9 及最大值 / P99.9。合并分箱给出总体上下界及估计值；另保留各张量段内采样分位数的等权中位数。 |
| 信号和分布 | 参考和方案各自的均值、总体标准差及 RMS，方差留存率、投影系数 α、正交误差相对 L2、参考值与误差相关、参考符号与误差相关 |
| KL | 固定 SFT 有符号分箱与按本张量参考尺度归一化的分箱，各提供参考到方案、方案到参考及双向和。 |
| 符号、零值和覆盖 | 同号缩小、相等、放大、非零归零、符号翻转的计数与比例；参考和方案的零值、零变非零、零误差、有效元素、分段占比、分位数采样量等 |

分位数汇总直方图将每个二倍区间均分为八个箱，保留每个箱的整数计数。总体分位数的单值取区间中点，最大值 / P99.9 的单值取最大值除以分位数中点。分母为零、相关系数无定义或空段时相应统计量留空。原报告的时间累计 dW 在「dW 逐坐标累计」单独查看；此处的单步有符号误差只比较当前采集步的输出。

仅重建报告也可从旧图表计算 10 个尺度字段和 31 个排名字段。缺少完整补算记录的分组会显示“待补算”及覆盖数，空值可以和真实零区分。CSV 的 records、contributing_records 和 full_records 分别表示本组选中输出记录数、旧分段图表有记录的数量和已补算的输出记录数。
