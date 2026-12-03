# 在 Ubuntu 上用内存做全量统计

将本包放在 `/data/deepseek`，使用已有的 CPU PyTorch 和 NumPy 环境。压缩分卷可用 Python zstandard 或系统 libzstd 读取。默认输入为此目录下的 `DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30`，包含 `FINAL_REPORT.json` 和两组分卷。若检出目录中仍是 Git LFS 指针，读取器会尝试使用同仓库已下载的本地 LFS 对象。

```bash
cd /data/deepseek
unzip -q DeepSeek_Online_Stats.zip
cd DeepSeek_Online_Stats
python3 run_online.py --plan
nohup python3 -u run_online.py >> /data/deepseek/deepseek_online.log 2>&1 &
tail -f /data/deepseek/deepseek_online.log
```

`--plan` 显示进程实际可用的 CPU、可用内存、tmpfs 余量、每批层数、并发进程及每进程 BLAS 线程数，不扫描分卷。按 Ctrl+C 可退出日志查看。作业中断后，在同一个工具目录重跑 `nohup` 命令会复用已完成且通过检查的层与局部 dW 位置。换了数据来源或配对策略时，使用新的 `--out`。

## 数据范围

该发布包的训练长度为 30 步，保存了 step 1、15、30 的张量。全量入口按发布清单读取两种精度、10 层、8 个 rank、4 个组件。操作数包括 W、A 和上游梯度 dY 及其已存消费布局。局部 GEMM 使用两侧各自在该位置的操作数，以 FP32 回放，保留层、rank、专家和 microbatch 身份。

在每个可对齐位置，分别计算每个采样步的 `dW_MXFP8 − dW_BF16`，保持张量原形状，以 FP64 逐坐标跨采样步累加。每个有效前缀报告累计张量的 mean、min、max、RMS 和总体 std，最终累计张量还提供可比较的有符号直方图。真实坐标不可对齐的位置或缺少的采样步会登记在覆盖表。各角色、元素计数、峰度、绝对 P99.9、误差和分位数的计算口径见 [指标说明](METRICS.md)。

## 临时空间和并行

默认使用 `/dev/shm`。每一批顺序读取两个压缩流，在 tmpfs 暂存该批层的核心文件，让操作数统计和 GEMM 共用同一批输入。分卷按批次回读。释放这一批后再处理下一批。程序不解包整套归档到数据盘，输出目录不保存 .pt 或全尺寸 .npy。磁盘上保留报告、图表和续跑所需的分层记录。实际报告大小取决于捕获记录数、专家数和图表。

先用 `df -h /dev/shm /data` 和 `free -h` 核对配额。服务器总内存与 tmpfs 可用容量可能不同。tmpfs 用量计入可用内存，Linux 如启用了 swap 可能换页。程序只接受位于 tmpfs 的工作目录。空间不足时可减少每批层数或并发数，若一层仍无法容纳，需指定更大的已挂载 tmpfs。无需修改原始分卷或重装环境。可在正式命令末尾使用以下参数。

| 参数 | 作用 |
|---|---|
| `--root /实际采集目录` | 指向含 FINAL_REPORT.json 的发布根目录 |
| `--out /结果盘/目录` | 指定持久统计结果目录。建议继续使用同一个结果目录续跑 |
| `--work-dir /路径` | 指定另一处有足够可用空间的 tmpfs |
| `--layers-per-batch 2` | 每批暂存两层。批次越大，分卷通常回读越少 |
| `--workers 4 --blas-threads 8` | 最多四个工作进程，每进程八个数值线程。线程总预算与本机可用 CPU 对照 |

## 查看结果

默认结果根目录为 `/data/deepseek/deepseek_online_results`。根目录的 `summary.json` 中，`success` 表示全量流程完成；`partial` 表示有缺失或回放未完成，详情见覆盖与问题表。

| 相对路径 | 内容 |
|---|---|
| `operands/report/index.html` | BF16/MXFP8 原始值、格式分布、单步配对以及操作数的跨步统计，可多选层和组件叠图 |
| `operands/report/metrics.csv`、`pairing.csv`、`issues.csv` | 操作数统计、配对及读取详情，均在同一 report 目录 |
| `dw_all/report/index.html`、`dw_all/report/metrics.csv` | 各局部 GEMM 输出和误差，包括 dW 逐坐标累计统计 |
| `dw_all/coverage.csv` | 各位置、各专家实际覆盖的步及状态 |

复制交互图册到电脑时，携带整个对应的 `report/`。若需用最终 dW 累计误差的边际分布生成仿真样本，可在统计结束后单独运行：

```bash
OUT=/data/deepseek/deepseek_online_results
python3 simulate.py --report "$OUT/dw_all/report" --out "$OUT/sim_dW" \
  --kind temporal --temporal-value sum --roles dW --layers 0 --ranks 2 \
  --components attn.wq_a --count 65536 --method empirical
```
