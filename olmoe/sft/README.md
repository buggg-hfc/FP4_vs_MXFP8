# OLMoE SFT 微调与诊断

生成写回 BF16 后的四格式算子表、dW 幅值分段和时间累计图，请使用 [统一采集与报告入口](../../unified_metrics/README.md)。

五种方案使用 OLMoE-1B-7B-0924、GSM8K 和相同的采样设定进行比较：BF16、MXFP8_train、HiF4_thr_3mm、NVINT4_dy_ts_ue5m3_3mm、NVFP4_dy_ts_ue5m3_3mm。训练、共同输入误差回放、验证 CE/PPL 与下游准确率分别有独立入口。

| 目录 | 历史来源 | 适用场景 |
|---|---|---|
| [metrics_v2](metrics_v2/README_SFT_H20.md) | `olmoe_sft_metrics_v2.7z` | H20 训练、BF16 共同输入回放、分层和专家指标、完整张量的投影系数 α 与正交相对 L2、Excel 汇总 |
| [point_bias](point_bias/README_POINT_BIAS.md) | `OLMoE_SFT_PointBias.tar.gz` | 逐点偏差、参考非零子集、五类符号、分组件和分幅值的累计报表与图册 |
| [downstream](downstream/README.md) | `OLMoE_SFT_Downstream_Accuracy.tar.gz`、`migrate_sft_eval.py` | GSM8K 与 ARC-Challenge 正确率、批量推理、共享 GPU 排队、进度迁移 |
| [plotting](plotting/) | `plot_olmoe_sft_v2.py`、`OLMoE_SFT_结果与图表.zip` 中的 `plot_sft.py` | v2 的离线 SVG/HTML 图册和早期图表导出。另一次单文件发布的 `plot_sft.py` 与 `point_bias/plot_sft.py` 字节相同。 |
| [原生预训练与 SFT 公共框架](../pretraining/olmoe_native/) | `OLMoE_0924_Native_BF16.tar.gz` | 基础 H20 SFT 版本、V100/B200 相关公共代码；旧训练记录依赖对应发布的源码指纹。 |

多个版本通过 Git 相对符号链接共用字节一致的量化、数据准备和诊断模块。依赖本版本启动目录或断点身份的入口保留在各自目录。在 Linux 的完整 Git 检出中可以直接运行。将单个项目复制到离线机时，从仓库根目录执行以下命令展开链接，得到可独立搬移的源码目录。

```bash
cp -aL olmoe/sft/metrics_v2 "/tmp/metrics_v2-standalone"
```

## H20 训练与误差报告

从本目录进入 `metrics_v2`。先激活实验使用的 Python/CUDA 环境，准备本地 HF 模型和 GSM8K 缓存。以下路径和 GPU 编号按实际分配设置。每个工具目录保留独立的训练与诊断模块，启动时在对应目录内运行。

```bash
cd metrics_v2
export PYTHON_BIN="$(command -v python3)"
export MODEL_DIR=/path/to/models/OLMoE-1B-7B-0924
export HF_HOME=/path/to/hf-cache
export SFT_WORK=/path/to/sft-work
export RUN_NAME=olmoe_sft_metrics_v2
export SHADOW=1 DIAG_DETAILED=1

bash run_sft_h20.sh smoke 0,1
bash run_sft_h20.sh train bf16 0,1
bash run_sft_h20.sh report
```

BF16 主轨迹的 shadow 在同一批输入上评估四种候选格式；各格式自身的训练轨迹另行运行。训练步、层和专家的筛选及范围见 [v2 说明](metrics_v2/README_SFT_H20.md)。需要逐点非零子集和 `point_bias` 表时使用 [PointBias 入口](point_bias/README_POINT_BIAS.md)。SFT 各版本的累计定义以各自手册及字段为准；预训练的 dW 跨步逐坐标累计由对应预训练实现输出。

从本目录绘制报告：

```bash
RUN="$SFT_WORK/runs/$RUN_NAME/OLMoE-1B-7B-0924/seed42"
python3 plotting/plot_olmoe_sft_v2.py "$RUN/diagnostics.xlsx" --out "$RUN/plots_v2"
```

## 下游正确率

评测脚本读取本地 checkpoint、tokenizer 和固定测试集，校验训练源码指纹与题集。已有原始下游工具压缩包时，可在本目录取出两个测试文件：

```bash
EVAL_ARCHIVE=/path/to/OLMoE_SFT_Downstream_Accuracy.tar.gz
tar -xOf "$EVAL_ARCHIVE" olmoe_sft_downstream/data/gsm8k_test.jsonl > downstream/data/gsm8k_test.jsonl
tar -xOf "$EVAL_ARCHIVE" olmoe_sft_downstream/data/arc_challenge_test.jsonl > downstream/data/arc_challenge_test.jsonl
```

首次准备题集也可使用 [固定版本的上游来源、许可证和 SHA-256](downstream/data/NOTICE.md)。GSM8K 使用上游原始 JSONL；ARC 可以将对应 test parquet 的 `to_pylist()` 行按原顺序、UTF-8 写为 JSONL，并由脚本校验完整题数和内容。执行 `--check` 时将 `--code` 设为当时训练用的源码目录，PointBias 的训练可填写 `"$PWD/point_bias"`。

```bash
python3 downstream/eval_downstream.py --root "$RUN" --code "$PWD/metrics_v2" \
  --model-dir "$MODEL_DIR" --tasks gsm8k arc_challenge --check
python3 downstream/eval_downstream_batched.py --root "$RUN" --code "$PWD/metrics_v2" \
  --model-dir "$MODEL_DIR" --tasks gsm8k arc_challenge
```

发布时将机器账号相关的 Python 路径改为当前环境的 `python3`，任务输出目录可用原有环境变量覆盖。`metrics_v2/SHA256SUMS` 对应此处的文件。
