# DeepSeek 采集张量与分布分析

30 步捕获数据的 W、A 和 dY 入口在 [online](online/README.md)。早期两步模型激活的 A/dA 离群值分析在 [dsv_outlier](dsv_outlier/README.md)。从相同 BF16 输入重放四种量化方案的算子误差分析在 [pseudoquant](../pseudoquant/)。

## 选择运行入口

| 数据或任务 | 脚本 |
|---|---|
| 检查 schema2 分卷、Git LFS 对象、采集端读取器 | [collect_schema2_v3.py](online/collect_schema2_v3.py)、[verify_schema2.py](online/verify_schema2.py) |
| 只分析 BF16 各组件，多个 CPU 进程顺序读取压缩流 | [run_bf16_only.py](online/run_bf16_only.py) |
| 同时分析 BF16 与 MXFP8 存盘值、配对误差、已捕获的累加步及 GEMM 输出 | [run_online.py](online/run_online.py)、[运行说明](online/ONLINE_RUN.md) |
| 分批全量分析及合并已完成的分批报告 | [run_full_analysis.py](online/run_full_analysis.py)、[FULL_RUN.md](online/FULL_RUN.md) |
| 按层、rank、组件、角色筛选分布并拟合生成样本 | [quick_capture_sim.py](online/quick_capture_sim.py)、[simulate.py](online/simulate.py) |
| 从压缩流导出真实 BF16 切片或保持原始形状 | [export_real_bf16.py](online/export_real_bf16.py) |
| 分析早期 step1/step2 的 A、dA、异常通道及能量集中度 | [dsv_outlier/analyze.py](dsv_outlier/analyze.py) |
| 基于离群分析报告的经验分布重新采样 | [simulate_distribution.py](dsv_outlier/simulate_distribution.py) |

## 从 BF16 和 MXFP8 采集分卷运行

在 Linux 上使用已安装 NumPy、PyTorch 的 Python 环境。分卷通过 zstandard 或系统 libzstd 读取。以下命令从本目录执行。将 DATA 设置为实际包含 FINAL_REPORT.json、BF16 和 MXFP8 分卷的目录，将 OUT 设置为本地输出盘。

```bash
export DATA=/data/deepseek/DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30
export OUT=/data/deepseek/results
mkdir -p "$OUT"
python3 online/collect_schema2_v3.py --root "$DATA" --check-lfs
python3 online/run_online.py --root "$DATA" --out "$OUT/online" --plan
```

原始 BF16 统计、双格式在线统计是两个独立入口。程序会根据可用 CPU、内存和 tmpfs 容量制定任务计划。

```bash
python3 online/run_bf16_only.py --root "$DATA" --out "$OUT/bf16" --work-dir /dev/shm
python3 online/run_online.py --root "$DATA" --out "$OUT/online" --work-dir /dev/shm
```

快速拟合会分别抽取四个组件的可用标量样本并建立仿真配置。下面的完整形状导出则保留选定位置的真实 BF16 位型和逻辑形状。

```bash
python3 online/quick_capture_sim.py --root "$DATA" --out "$OUT/quick" \
  --step 1 --layer 0 --method auto --dtype float32 --count 65536
python3 online/export_real_bf16.py --toolkit online --root "$DATA" \
  --step 1 --rank 2 --layer 0 --full-shape --out "$OUT/bf16-original.zip"
```

报告支持定义在 [METRICS.md](online/METRICS.md) 中的数值格式、分段、零值、分位及误差指标；实际输出取决于数据布局和张量可匹配性。方法与 dtype 的可选值可通过 `python3 online/simulate.py --help` 查看。

## 历史交付

| 原文件 | 归档位置 |
|---|---|
| dsv_outlier.zip | dsv_outlier/ |
| DeepSeek_Online_Stats.zip | online/，包括 Full Analysis 入口、通用 CLI、仿真及测试 |
| DeepSeek_Full_Analysis.zip、DeepSeek_Dump_Numeric_v2.zip、DeepSeek_Dump_Numeric_v1.zip | [history/releases.json](history/releases.json) 列出源码基线、版本关系和 SHA-256。变更保存在 `history/changes/`。 |
| run_bf16_only.py、export_real_bf16.py、quick_capture_sim.py、collect_schema2_v3.py | online/ 下的同名脚本 |
| collect_schema2.py、collect_schema2_lfs_v2.py | [collect_schema2_lfs_v2.py](history/probe_v2/collect_schema2_lfs_v2.py)，这两个原始交付的内容相同。 |

历史还原命令只依赖 Python 标准库，在新目录写出独立源码和原有可执行权限。它先校验基线，再逐版应用标准 RCS 行差异（`diff -n`）并核对各版本的 SHA-256。仓库内的服务器示例路径统一为 `/data/deepseek`。报告示例可用 `online/examples/make_demo.py` 从合成数据生成。

```bash
python3 history/restore.py DeepSeek_Full_Analysis /tmp/deepseek-full-analysis
cd online
python3 -m unittest discover -s tests
```

维护历史差异时，可用 `diff -n 基线文件 历史文件` 生成对应的 `.rcs` 文件。变更基线源码后，请在临时目录还原受影响版本，核对原发布的校验摘要。
