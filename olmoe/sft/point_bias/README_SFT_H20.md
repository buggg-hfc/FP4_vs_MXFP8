# OLMoE-1B-7B-0924 全参数 SFT · 1–4 张 H20

用同一份 OLMoE Base 权重、GSM8K 划分和样本顺序比较五条独立训练轨迹。正式任务会从本地 Hugging Face safetensors 加载所有参数。tiny 模型专用于工程自检。预训练命令见 [README.md](README.md)。

## 准备模型和环境

服务器上的默认路径如下。环境变量可覆盖这些路径，已分配的 GPU 用物理卡号或调度器设置的 `CUDA_VISIBLE_DEVICES` 选择。

| 用途 | 默认路径 |
|---|---|
| Python | `$(command -v python3)`，可设 `PYTHON_BIN` |
| Base 模型和 tokenizer | `/mnt/nvme1n1/wgbias/models/OLMoE-1B-7B-0924`，可设 `MODEL_DIR` |
| 已缓存的 GSM8K | `/mnt/nvme1n1/wgbias/hf`，可设 `HF_HOME` |
| 数据、运行结果与编译缓存 | 默认在 `/mnt/nvme1n1/wgbias` 下，可通过 `SFT_WORK` 单独迁到空间充足的持久盘 |

正式 SFT 入口接受标准 Hugging Face 模型目录。如果要使用自己预训练出的权重，可将导出的同架构 HF safetensors 和对应 tokenizer 放在另一目录，并设置 `MODEL_DIR` 指向它。训练器的原始 ZeRO 分片目录用于原任务续训。

从 [AllenAI 发布的 Base 模型](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/main) 取得配置、tokenizer、权重索引及所有 safetensors 分片。已有完整模型时直接复用。在可以联网的机器上，也可用以下 Python 下载，完成后把整个模型目录传到训练机上表路径。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("allenai/OLMoE-1B-7B-0924", local_dir="OLMoE-1B-7B-0924",
                  allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
PY
```

训练机默认开启 Hugging Face 离线模式，读取之前的 `openai/gsm8k` 缓存。也可以设置 `DATA_SOURCE=/路径/train.jsonl` 使用相同的训练记录，记录采用 `question` 与 `answer` 字段。正式数据与 tiny 数据独立。使用含 CUDA 的 PyTorch 2.8、Transformers 4.51.3、DeepSpeed 0.17.6、Accelerate 1.7.0（wgbias 共用环境）、safetensors、datasets 和 openpyxl；CPU 卸载另需可工作的 DeepSpeedCPUAdam 扩展。启动脚本直接调用所选解释器，使用 PyTorch SDPA。先运行 check 可在分配的节点上验证环境。

## 启动和恢复

以下以两张已分配 H20、输出放在第二块 NVMe 为例。把 `SFT_WORK` 设成自己有写权限的持久目录；后续所有命令沿用同一值。

```bash
export SFT_WORK=/mnt/nvme2n1/$USER/olmoe-sft
bash run_sft_h20.sh check 6,7
bash run_sft_h20.sh smoke 6,7
bash run_sft_h20.sh all 6,7
```

`all` 会准备或复用数据，顺序完成 BF16、MXFP8、HiF4、NVINT4 和 NVFP4，并生成报告。默认 `WINDOW_HOURS=0`，每种格式跑到目标步数。若显卡有时限，可用 `WINDOW_HOURS=6 bash run_sft_h20.sh all 6,7` 给五种格式合计六小时，到期前存档，下次用同一命令继续。有外部作业截止时间时，启动器会遵守传入的 `OLMOE_SESSION_DEADLINE`。单格式也可独立运行。

```bash
bash run_sft_h20.sh train hif4_thr_3mm 6,7
bash run_sft_h20.sh status
bash run_sft_h20.sh report
```

手动暂停用 `bash run_sft_h20.sh stop hif4_thr_3mm`。保存点位于完整优化器更新边界。默认每 20 次更新或约 30 分钟保存，窗口结束前预留 20 分钟，保留最近两代已提交的 ZeRO 检查点。一次窗口需容得下一次更新及一次分片写盘。建议用 `STOP_AFTER=1 bash run_sft_h20.sh train bf16 6,7` 实测正式模型单次更新、单代大小与保存时长，再安排下一窗口。之后去掉 `STOP_AFTER` 即可续训。

1、2、3、4 卡可分别指定，例如 `6`、`6,7`、`4,5,6`、`4,5,6,7`。单卡默认 ZeRO-3 加 CPU 卸载，多卡默认 ZeRO-3 加 GPU 优化器。如需在两卡上卸载，首次运行前设 `export OPTIMIZER_OFFLOAD=cpu`。同一训练轨迹续训时保持卡数、卸载方式、数据、种子与数值配置一致；不同卡数的独立实验用新的 `RUN_NAME`。

## 数据、指标和观测范围

- 取 GSM8K 的 train split。精确题答去重后，将规范化后的相同题目分到同一侧，固定划出约 5% 验证。采用 wgbias 的 `Question: ...\nAnswer:\n` 模板，题干和答案分开编码，答案末添加 EOS；总长超过 512 的记录整条剔除。以 OLMoE tokenizer 实际生成的 `manifest.json` 为准，保留训练/验证条数、答案 token 数与内容哈希。
- 五组的训练目标都是答案和 EOS 上的 teacher-forced CE。题干参与上下文，题干和补齐位置不计入 CE。对全卡、全累积 microbatch 的有效答案 token 计权。验证遍历完整留出集，PPL=`exp(CE)`。此处 PPL 衡量答案建模质量，结果文件不含生成式 GSM8K 最终答案准确率。
- 默认训练 seed 42、划分 seed 1234、200 次 AdamW 更新、每步 16 个真实样本、每卡 microbatch 1、峰值 LR `1e-5`、预热 6 步后线性衰减、weight decay 0.01、梯度裁剪 1。3 卡时以忽略标签补齐末尾空槽，仍每步消耗 16 条真实记录。每格式默认处理 3,200 个样本出现次数，实际监督 token 数写入逐步日志。
- 训练格式为 `bf16`、`mxfp8_train`、`hif4_thr_3mm`、`nvint4_dy_ts_ue5m3_3mm`、`nvfp4_dy_ts_ue5m3_3mm`。q/k/v/o 及每个专家的 up/gate/down 使用本组格式，router、LM head 和注意力 SDPA 为 BF16。两侧 BF16 域求残差，NV 的反向 dY 残差复用主项 tensor scale，3MM 保留 FP32 累加与加法。
- 五种格式的自身训练轨迹保留训练与验证 CE/PPL、loss、学习率和吞吐。算子误差只在 BF16 训练的共同输入回放中采集，四种候选各自与同一组操作数的 BF16 结果比较。
- 回放默认采样第 1、20、40、…、200 次更新的首个 microbatch，第 0/7/15 层和专家 0/21/42/63。报告按前向、dX、dW 输出误差和符号统计。固定层、专家、投影和 GEMM 方向的 E[Δ] 分别给出当前采样步均值和按有效坐标数加权的累计均值。误差统计同时提供全部坐标和 BF16 参考值非零两种范围。
- SFT 默认在第一步、验证间隔和最后一步记录验证 CE/PPL。ΔCE 使用同种子、同训练协议、同验证集及有效 token 数的同一步 BF16 验证记录。
- 新版回放采集前向、dX、dW 的五个 BF16 幅值百分位，并输出各投影及全部采样投影的全幅值汇总。已有日志的覆盖差异与查看方式见 `README_POINT_BIAS.md`。
- 默认目录 `$SFT_WORK/runs/olmoe_sft_h20/OLMoE-1B-7B-0924/seed42/` 包含 `summary.csv`、`diagnostics.xlsx` 和 `diagnostics.html`。报表只读取已经随 checkpoint 提交的训练步。每次训练日志中 `tokens` 和 `total_tokens` 是本步、累计监督答案 token 数。

### 默认数据量核对

使用发布版 OLMoE tokenizer（模型 revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5`）和 OpenAI GSM8K 官方 train JSONL 实测：7,473 条题答中，7,100 条进入训练集，373 条进入验证集。训练集全量有 687,234 个答案及 EOS token。默认 seed 42、200 步 × 16 条实际消耗 **309,294 个监督 token/格式**。每次全量验证有 **35,458 个监督 token**。对应的验证内容 SHA256 为 `94e72931675843427fc6db4f3e3b74f0950dafbb4d994912ff2afe3ad095999b`。换 tokenizer、划分、种子或训练步数应以本次数据及日志为准。

## 磁盘预算

算子诊断在 BF16 回放时按步写入压缩统计量。各格式的训练与验证数值写入 JSONL 日志。可用 `status` 查看实际磁盘占用。

全参 ZeRO-3 checkpoint 的磁盘开销远高于上述诊断。五组按默认各保留两代，写新一代时还需要临时空间。盘紧张时可从首窗口起设置 `KEEP_CHECKPOINTS=1` 并用空间足够的 `SFT_WORK`；上一代在新一代成功提交后才轮换。模型指纹和数据哈希随运行保存，源目录必须能在恢复时访问。
