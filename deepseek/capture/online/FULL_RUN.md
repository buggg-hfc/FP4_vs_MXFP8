# 导出完整局部 dW 累计张量

以下入口会把每个可对齐的局部 dW 的完整 FP64 累计张量写到硬盘。磁盘有限且只需要统计表和图表时，请使用 [在线全量统计](ONLINE_RUN.md) 中的 `run_online.py`。

从本目录运行。默认采集根目录为 `/data/deepseek/DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30`，结果放在 `/data/deepseek/deepseek_full_results`。两侧各 30 步训练只在 step 1、15、30 抓取张量。发布契约共 8 rank、10 层、4 个组件、5,760 个核心文件。

```bash
free -h
df -h /data /dev/shm
nohup python3 -u run_full_analysis.py --layers-per-batch 2 > /data/deepseek/deepseek_full.log 2>&1 &
tail -f /data/deepseek/deepseek_full.log
```

`Ctrl+C` 退出 tail 后，nohup 启动的分析会继续。程序在 CPU 上计算。请使用已有的 NumPy/PyTorch 环境。真实 .pt 的加载与 Schema 2 解码用到 CPU PyTorch，zstd 分卷可用 Python zstandard、系统库或随原工具支持的解压实现。材料已在本地 LFS 对象缓存中时可直接流式读取。程序把一批层的核心文件暂存一次，先计算原值、单步配对和跨步张量统计，再回放各 rank、各全局专家的局部 FP32 GEMM 并累加 dW。中断后以相同输入、输出目录和参数再次启动，程序复用完成的层和通过完整性检查的 dW 结果。未完成的暂存批次会重新读取。

## 数值与保存范围

- 原值统计和直方图覆盖两侧捕获的 W、A 和传入梯度 dY，以及实际存在的前后向消费布局。跨运行单步误差和跨步累计仅对满足相应配对条件的记录计算，覆盖表列出跳过原因。
- 每个可累计位置先有原形状的有符号差值 `MXFP8 − BF16`，再在采样步上逐坐标累加，使用 FP64 统计每个前缀的 mean、min、max、RMS、总体 std。默认保留 W/A/dY 的累计统计，并在磁盘上长期保存所有成功回放的完整局部 dW 累计误差张量。跨步跟踪 A/dY 默认核对有序样本/路由。按数组下标跟踪不同样本时可显式传 `--temporal-positions slots`，形状与步内配对仍要满足条件。
- 局部 dW 分别由两条训练轨迹实际保存的 A、dY 在 CPU 以 FP32 计算，使用完整矩阵与完整 token 归约。各层、rank、专家和 microbatch 各自保留。它描述局部梯度的轨迹差异，包含各自输入、路由和先前更新的影响。
- 所有需保留的 W/A/dY 最终张量可用 `--keep-operand-sums`。请在首次启动时添加，或选新的 `--out`。例如 `python3 -u run_full_analysis.py --layers-per-batch 2 --keep-operand-sums --out /data/deepseek/deepseek_full_with_tensors`。

## 空间与读流

按本批次样例形状外推，8 个 rank × 10 层的全尺寸局部 dW 最终数组约 113.28 GiB。保留所有可配对操作数的最终数组时，仅正向 W 预计再需 113.28 GiB，此外还有反向 W、符合条件的 A/dY、报告和工作文件。同一个参数在不同消费方向可以有独立记录。具体占用随数据与覆盖而变。/data 上的已有分卷/LFS 对象所占空间另计。

`--layers-per-batch 2` 对十层最多分五批，每批顺序读两个归档。在报告相同覆盖的条件下，增大批次可以减少重复解压，暂存更多层会增加空间。默认批次大小为一层。输入仍是压缩分卷时，每层的样本载荷和 scale 外推约 31 GiB，实际还包括其他字段、分组容量和回放临时文件。自动选择工作目录会考虑系统当前可用内存、常见容器上限和 /dev/shm 剩余空间。空间不足会回到结果盘的 work/。启动日志会列出选中的目录和剩余 GiB。可以使用 `--work-dir /另一数据盘/临时目录` 覆盖；持久结果由 `--out` 控制。请让输出和工作目录位于采集输入树之外。

## 完成后打开

| 文件 | 内容 |
|---|---|
| `summary.json` | 本次全量任务状态、完成的层以及两个报告的状态 |
| `operands/report/index.html` | 全层可筛选、叠加比较的原值、配对、时间累计及采集端 loss 指标 |
| `operands/report/summary.json`、`pairing.csv`、`issues.csv` | 实际成员数、配对覆盖、跳过原因 |
| `dw_all/report/index.html`、`metrics.csv` | 局部 dW 的跨步统计，支持跨层和组件比较 |
| `dw_all/coverage.csv` | 每个位置的匹配步、完整性及其 `dW_signed_sum.npy` 相对路径 |

每层的独立图册位于 `operands/layers/layer_XX/report/`。下载完整图册请连同相应的 charts 子目录下载。总任务完成前可查看已写好的层报告和各位置的 dW 结果。合并后还可对原始值或 dW 最终误差拟合并生成仿真数据，示例如下。

```bash
OUT=/data/deepseek/deepseek_full_results
python3 simulate.py --report "$OUT/operands/report" --out "$OUT/sim_A" \
  --runs bf16,mxfp8 --roles A --phases forward --layers 0,3 --ranks 2 \
  --steps 1,15,30 --components attn.wq_a --method auto --count 65536
python3 simulate.py --report "$OUT/dw_all/report" --out "$OUT/sim_dW" \
  --kind temporal --roles dW --layers 0 --ranks 2 --components attn.wq_a \
  --method auto,empirical --count 65536
```

只需全量原值、直方图和单步误差时，原工具的 `bash run_capture.sh full` 仍然可用，输出位于 `deepseek_numeric_v2_results/full/report/`。各项分位数、抽样和配对的口径见 `METRICS.md`。
