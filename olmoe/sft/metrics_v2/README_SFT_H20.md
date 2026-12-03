# OLMoE-1B-7B-0924 全参数 SFT · 1–4 张 H20

用同一份 OLMoE Base 权重、GSM8K 划分和样本顺序比较五条独立训练轨迹。正式任务会从本地 Hugging Face safetensors 加载所有参数。tiny 模型专用于工程自检。预训练命令见 [README.md](README.md)。

## 本轮只补算子指标：BF16 主轨迹与四格式共同输入回放

只补 `dW` 分段有符号误差、信号保留系数 `alpha`、正交相对 L2 误差时，训练一次 BF16，并保持 `SHADOW=1`。采样步会用 BF16 主轨迹的同一组局部权重、输入、路由和上游梯度回放四个候选格式的 Fwd、Dgrad、Wgrad。这里的候选结果是共同输入下的局部算子对比；候选格式独立训练后的 CE、PPL、下游 Acc 仍需独立训练评估。

本版默认运行名是 `olmoe_sft_h20_metrics_v2`。升级后使用新运行目录，从同一 Base 权重和种子重跑。旧运行的源码与诊断配置指纹不能直接用于本版续训，旧摘要也无法补出没有采集的层、专家和完整张量信息。新格式任务自身仍支持自动断点恢复。

以下使用一个明确的新运行名，后续 `train/status/report` 沿用这些环境变量。GPU 列表替换为已分配卡号。

```bash
export SFT_WORK=/mnt/nvme2n1/$USER/olmoe-sft
export MODEL_DIR=/mnt/nvme1n1/wgbias/models/OLMoE-1B-7B-0924
export RUN_NAME=olmoe_sft_metrics_v2
export SHADOW=1
export DIAG_DETAILED=1

# 先用 tiny 验证两卡的 BF16 主轨迹、四格式回放和断点恢复。
bash run_sft_h20.sh smoke 6,7

# 正式重跑，保持原默认 200 步的训练日程。
bash run_sft_h20.sh train bf16 6,7

# 单格式 train 结束后手动生成报告。恢复训练重复上面的 train 命令。
bash run_sft_h20.sh status
bash run_sft_h20.sh report
```

现有 Python 环境路径不同时，另设 `PYTHON_BIN`。本轮不需要调用 `all`。只关心上述三项算子指标时，可在首次正式启动前设 `KL_SNAPSHOTS=0`，跳过权重和 token KL 快照；普通验证 CE/PPL 仍遵循 `EVAL_EVERY`。

| 配置 | 默认值与含义 |
|---|---|
| `DIAG_EVERY` | 20，另采第 1 步和最后一步 |
| `DIAG_LAYERS` | `auto`，正式模型采 0、7、15 层 |
| `DIAG_EXPERTS` | `auto`，正式模型采专家 0、21、42、63 |
| `DIAG_ELEMENTS` | 4096，每次每 rank 的逐元素统计坐标上限 |
| `DIAG_DETAILED` | 1，启用本轮新增三项与层/专家明细 |
| `DIAG_TENSOR_CHUNK_ELEMENTS` | 262144，完整张量归约的临时分块大小 |
| `SHADOW` | 1，在 BF16 主轨迹回放全部四个候选格式 |

默认每个采样步只观测首个 microbatch。若需要所有层和专家，在新运行首次启动前设置 `DIAG_LAYERS=all`、`DIAG_EXPERTS=all`；回放的 GEMM 数量会随覆盖范围增加。`alpha` 与正交误差对每个被选中 GEMM 的完整输出计算，`DIAG_ELEMENTS` 不限制它们的元素范围。

新增四张工作表位于 `$SFT_WORK/runs/$RUN_NAME/OLMoE-1B-7B-0924/seed42/diagnostics.xlsx`，HTML 报告同目录。共同输入候选行的运行名称为 `bf16/shadow/<候选格式>`。

| 工作表 | 统计内容 |
|---|---|
| `dW分段_逐步` | 层、专家、投影、Wgrad、幅度百分位、样本数、误差和、均值 |
| `dW分段_累计` | 同一分组跨采样步累计的误差和除以样本总数 |
| `张量指标_逐步` | 层、专家、投影、方向、rank、microbatch、完整 shape、alpha、正交相对 L2 |
| `张量指标_累计` | 当步先对有效张量等权平均，再跨有效采样步等权平均 |

`dW` 仍在入样坐标内按 BF16 参考绝对值稳定排序，分成 0–10%、10–30%、30–50%、50–70%、70–100% 的互斥元素数量百分位，另保留全部坐标行。分段均值保留误差正负号。这里的 `dW` 是梯度通信、累积、裁剪与 AdamW 之前的局部单次 GEMM 输出。

完整张量指标计算 `alpha=<候选,参考>/||参考||²` 和 `r_perp=||候选-alpha*参考||/||参考||`，不减均值。每个 rank 的完整张量分别计算，先开方得到 L2 误差再汇总。参考能量为零记 NA，未激活专家记未观测，均不按零指标参与平均。设备上使用分块 FP64 归约，仅保存摘要，原始激活与梯度张量不落盘。

算子摘要使用 v2 格式，读取与报表继续兼容 v1 旧摘要，旧版缺失明细标记为未采集。原有 ULP、MAE、相对误差、符号、采样方差、CE/PPL 和 KL 的计算口径沿用旧版；新增指标使用单独的详细表。

回归检查可运行 `python -m unittest discover -s tests -v`，CPU 即可验证公式、分段、日志、报表与 Gloo 双进程聚合。若本机明确禁止本地 socket，可设 `OLMOE_SKIP_GLOO_TESTS=1`，仅跳过两个真实通信检查；无网络传输的双 rank 载荷汇总用例仍会执行。H20 上的 `smoke` 用于实际 CUDA/NCCL/ZeRO-3 验证。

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
- BF16 训练时，工作簿中 `bf16/shadow/<候选>` 用相同权重、路由、输入和上游梯度重算每个候选 GEMM，衡量相同条件下的局部误差。候选格式真实训练时，另在该格式自己的激活和梯度上计算配对的 BF16 GEMM。共同输入回放只写统计摘要，各组验证 CE/PPL 则来自各自独立训练并以同格式推理的模型。首次启动时设 `SHADOW=0` 可关闭共同输入回放。
- 默认采第 1、20、40、…、200 次更新的首个 microbatch，各 rank 均参与；选第 0/7/15 层、每层专家 0/21/42/63，每个 GEMM 方向最多 4,096 个坐标。前向、dX、dW 均统计最终 BF16 回写前的误差。逐步报告 ULP、相对/绝对误差、方差留存率、E[Δ] 和五类符号。小值分段覆盖前向和 dX。跨步只累计 E[Δ]，用累积有符号误差和除以累积样本数。共同输入回放记录和各自轨迹记录独立累计。算子观测包含被监测层处理的提示词位置；答案掩码适用于损失、验证和下一 token KL。比较 dY 相关的偏差时保持相同卡数，ZeRO 的分布式梯度平均会影响本地 GEMM 所见的 dY 尺度。
- 下一个 token KL 取固定验证答案/EOS 位置，默认每次 16 个位置，在各位置遍历整个词表，方向为 KL(BF16 ∥ 候选)。权重 KL 比较同步数上两条训练轨迹权重的有符号直方图。先训哪组都可以；同一步 BF16 快照可用后重新生成报告即可。
- 默认目录 `$SFT_WORK/runs/olmoe_sft_h20_metrics_v2/OLMoE-1B-7B-0924/seed42/` 包含 `summary.csv`、`diagnostics.xlsx` 和 `diagnostics.html`。设置 `RUN_NAME` 时使用指定目录。报表只读取已经随 checkpoint 提交的训练步。每次训练日志中 `tokens` 和 `total_tokens` 是本步、累计监督答案 token 数。

### 默认数据量核对

使用发布版 OLMoE tokenizer（模型 revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5`）和 OpenAI GSM8K 官方 train JSONL 实测：7,473 条题答中，7,100 条进入训练集，373 条进入验证集。训练集全量有 687,234 个答案及 EOS token。默认 seed 42、200 步 × 16 条实际消耗 **309,294 个监督 token/格式**。每次全量验证有 **35,458 个监督 token**。对应的验证内容 SHA256 为 `94e72931675843427fc6db4f3e3b74f0950dafbb4d994912ff2afe3ad095999b`。换 tokenizer、划分、种子或训练步数应以本次数据及日志为准。

## 磁盘预算

算子诊断在设备上完成归约，按步写入压缩统计量。默认五种格式共 55 份 KL 快照，16 个答案位置、50,304 词表的 FP32 对数概率数组合计约 169 MiB（压缩前），另加权重直方图和元数据。用 `status` 查看实际磁盘占用。

全参 ZeRO-3 checkpoint 的磁盘开销远高于上述诊断。五组按默认各保留两代，写新一代时还需要临时空间。盘紧张时可从首窗口起设置 `KEEP_CHECKPOINTS=1` 并用空间足够的 `SFT_WORK`；上一代在新一代成功提交后才轮换。模型指纹和数据哈希随运行保存，源目录必须能在恢复时访问。
