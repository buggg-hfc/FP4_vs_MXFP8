> 本包已增加 SFT 详细指标 v2。本轮仅重跑算子指标时，请先阅读 [README_SFT_H20.md](README_SFT_H20.md) 的首节，使用新 RUN_NAME 训练 BF16 并开启 SHADOW。下文保留原预训练使用说明；当前源码与旧运行指纹不同，请使用新运行目录，旧运行的兼容升级承诺仅适用于原发布版源码。

# OLMoE-1B-7B-0924 预训练与 SFT · 原生 BF16 · 五种格式

在 1–4 张 H20 上从公开 Base 权重运行 GSM8K 全参 SFT，请使用 [SFT 启动与指标说明](README_SFT_H20.md) 中的 `run_sft_h20.sh`。

这套单机脚本适用于支持原生 BF16 的 B200、H800、H20。正式运行使用完整的 0924 模型架构，随机初始化。默认语料为 AllenAI 发布的 OLMoE-Mix-0924，五种格式共享冻结的数据文件。五条训练轨迹分别保存，验证均使用各自的训练格式。

## 上机运行

在持久盘解压。使用已有 CUDA 版 PyTorch 的独立环境，Python ≥3.10、PyTorch ≥2.8。B200 的 PyTorch 构建需要包含 Blackwell 支持。安装脚本保留现有 torch 版本并安装 Transformers 4.51.3、DeepSpeed 0.17.6 等配套依赖。CPUAdam 卸载需要能编译该扩展的环境；可用两张卡先测试 GPU 优化器。

```bash
tar -xzf OLMoE_0924_Native_BF16.tar.gz
cd olmoe_native
# 改为实际分配的卡号和工作盘。后续会话继续使用同一 OLMOE_WORK。
export CUDA_VISIBLE_DEVICES=0,1
export OLMOE_WORK=${HOME}/olmoe-native
export PYTHON_BIN="$(command -v python)"
bash run_native.sh install
bash run_native.sh check
bash run_native.sh smoke hif4_thr_3mm
bash run_native.sh data
WINDOW_HOURS=6 bash run_native.sh all
```

`check` 在可见 GPU 上测 BF16 输入、FP32 输出的五格式矩阵乘、NCCL 和优化器。`smoke` 用 tiny 模型练两步，写盘，用新进程恢复再练两步。期望看到 `resume step 2` 和第 4 步的同格式验证 CE/PPL。`data` 只需运行一次，可以在独立的联网 CPU 节点准备好，再将整个数据目录放上训练节点的持久盘。正式模型从头训练，只需 tokenizer 和数据。要先用真实 6.92B 参数测单步显存、吞吐和分片写盘，可在准备数据后运行 `STOP_AFTER=1 WINDOW_HOURS=6 bash run_native.sh train bf16`，再运行 `bash run_native.sh status`。之后执行 `all` 将直接利用此正式检查点，学习率仍按原总步数计算。

```bash
# 下一次拿到 24 小时，用相同模型、数据、卡数和工作目录继续。
WINDOW_HOURS=24 bash run_native.sh all

# 单独训练一条轨迹
WINDOW_HOURS=6 bash run_native.sh train nvfp4_dy_ts_ue5m3_3mm

# 在第二个 shell 中查看进度、请求当前格式提前落盘、生成同格式验证比较表
bash run_native.sh status
bash run_native.sh stop nvfp4_dy_ts_ue5m3_3mm
bash run_native.sh report
```

第二个 shell 同样需要设置 OLMOE_WORK、RUN_NAME（用过自定义值时）和 TRAIN_SEED。多个节点并行时，每台各自执行一个不同方案的 `train`，可共享只读数据。每条训练轨迹是单机 ZeRO-3；同一目录有互斥锁。默认 1 张卡用 CPU 卸载优化器，2 张及以上用 GPU 优化器。可在启动时显式设置 `OPTIMIZER_OFFLOAD=cpu` 或 `none`。可用主机 RAM、设备显存与卡间互联会影响能否按所选 microbatch 运行。单卡希望连烟测也验证 CPUAdam 时，使用 `OPTIMIZER_OFFLOAD=cpu bash run_native.sh smoke hif4_thr_3mm`。

## 数值定义

| 训练方案 | 注意力 Q/K/V/O 和每个专家的 gate/up/down |
|---|---|
| `bf16` | BF16×BF16 矩阵乘 |
| `mxfp8_train` | 按归约维做 MXFP8 量化与重构，1 次矩阵乘 |
| `hif4_thr_3mm` | HiF4 阈值量化，主项和两项交叉补偿 |
| `nvint4_dy_ts_ue5m3_3mm` | NVINT4 仿真，反向 dY 单独使用 FP32 tensor scale |
| `nvfp4_dy_ts_ue5m3_3mm` | NVFP4 仿真，反向 dY 单独使用 FP32 tensor scale |

五种方案的 FWD、dX、dW 走同一组显式线性层。BF16 为实际 GEMM 乘数类型。低精度值通过软件量化，再以 BF16 承载重构值。每次 GEMM 用 FP32 输出及 FP32 累加，并关闭 BF16 reduced-precision reduction。3MM 使用 BF16 减法构造残差，依序执行 `(A0·B0 + A0·B1) + A1·B0`，两次加法均在 FP32 中完成，最后一次转回 BF16。NV 两组的残差 dY 复用其主项 tensor scale，残差的 block scale 根据本组残差取值，用 UE5M3 表示。对 NV 带 tensor scale 的值，BF16 乘数的舍入可以让结果与 V100 的 FP32 承载仿真有所差别。

路由器、LM head 和注意力 SDPA 在五组中均用 BF16。路由软最大值、路由正则和 CE 使用 FP32 计算。初始化先以 FP32 生成样本，再写入 BF16 模型参数，ZeRO-3 据此建立 FP32 master weights。后续 AdamW 使用 FP32 主权重和优化器矩。官方训练使用 FSDP 混合精度，优化器初值与内核不保证逐位一致。正式训练日志的 `mean_ce` 是下一 token 的 CE，训练目标另加 `0.01 × router_aux_loss + 0.001 × router_z_loss`。验证 PPL 为验证 CE 的指数。模拟结果用于比较训练质量，模拟吞吐不能代表商用 FP4/FP8 原生算子的吞吐。

## 官方主训练与本地默认试验

| 项目 | 官方主训练配置 | 随包默认试验 |
|---|---|---|
| 网络 | 16 层、宽 2048、16 头、每层 64 专家选 8、每专家 FFN 宽 1024 | 相同架构，约 6.92B 总参数 |
| 上下文、seed | 4096、6198 | 4096、6198 |
| 初始化及优化器 | 标准差 0.02 的截断正态（±3σ），AdamW，峰值 LR 4e-4，betas=(0.9,0.95)，eps=1e-8，weight decay=0.1，梯度裁剪 1 | 同参数；使用 HF 模型和 ZeRO-3 |
| 每次更新 | 1024 条序列，4,194,304 个预测 token | 8 条，32,768 个预测 token |
| 训练预算 | 主阶段余弦以 5T token 为跨度；论文另外描述末段退火 | 每格式 3,072 次更新，100,663,296 个训练预测 token，131,072 个验证预测 token |
| 学习率 | 10,485,760,000 token warmup，之后余弦至峰值的 10% | 默认前 92 次更新 warmup，之后在本试验内余弦至 4e-5 |
| 样本及顺序 | 官方公开语料，原训练做全局 shuffle | 按来源 token 占比构造固定的训练和验证子集，并复用其二进制哈希 |

默认 100.66M 适合对比早期预训练，不足以复现公开模型最终能力。正式训练预算与一次资源窗口长度独立。举例，在同一份 100.66M 数据上测官方全局 batch 和主阶段 token 学习率的前 24 次更新，可以运行以下命令。如此短的对照全程处于官方 warmup 内。

```bash
GLOBAL_BATCH=1024 STEPS=24 SCHEDULE=official_tokens WINDOW_HOURS=6 bash run_native.sh train bf16
```

换用完整官方 batch 会显著增加单次更新时长，需为最后一次更新和写盘预留足够时间。此例与默认短程试验分目录。只想换更大 token 预算时，先设置 `STEPS`、`GLOBAL_BATCH`、`SEQ_LEN`，在相同设置下依次执行 `data` 和 `all`。训练预测 token 总数为三者之积。`GLOBAL_BATCH` 必须能整除成卡数 × 单卡 `MICRO_BATCH` 的整数倍。默认验证集按完整 batch 评估，自定义时以 evaluation.jsonl 的实际 valid_tokens 为准。

## 数据和恢复

公开语料和预训练配置来自 [OLMoE 的官方数据集](https://huggingface.co/datasets/allenai/OLMoE-mix-0924)、[官方训练 YAML](https://github.com/allenai/OLMoE/blob/357454f4f647385839c0ff6b99a688dc7cd9c13f/configs/OLMoE-1B-7B-0924.yml) 及[论文](https://arxiv.org/abs/2409.02060)。本地按文档划分训练与验证，默认混合语料使用官方训练 tokenizer `allenai/gpt-neox-olmo-dolma-v1_5`（版本 `8571ec72989ee67572049df907dec46cebe92335`），EOS 为 50279，预测标签包括打包边界的下一 token。数据目录有 train.bin、valid.bin 及记录配方和哈希的 manifest.json。纯 DCLM 对照需在 `data` 和 `train/all` 上都加 `CORPUS=dclm-baseline`，默认输出目录会自动区分语料。

配比取自官方数据卡公布的 token 数。按下表各来源归一化；数据卡中的 token 数经过取整。对短程试验，固定各来源预算可以让低占比的数学语料也进入训练和验证。

| 来源 | 近似 token 占比 |
|---|---:|
| DCLM-Baseline | 94.8802% |
| StarCoder | 2.4826% |
| peS2o | 1.4060% |
| arXiv | 0.5186% |
| OpenWebMath | 0.3122% |
| Algebraic Stack | 0.3097% |
| English Wikipedia + Wikibooks | 0.0907% |

默认混合语料锁定含七个公开组件的版本 `2a28489529f3415d648518a8a0136bb0bfc5934b`。在每个来源内按文件大小加权、固定顺序取分片，选中的各来源文档再按内容哈希混排。为减少来源误分，arXiv 取编号的 RedPajama 分片，Algebraic Stack 中明确带 proofpile-arXiv 文档 ID 的条目跳过。这是可复现的小样本构建规则；官方完整 5T 训练的全局次序另有不同。数据版本、分项配额、实际用量和 tokenizer 版本记录在 manifest 中。离线准备时，可传入保留 `data/<组件>/` 目录结构的本地语料以及本地 tokenizer。

```bash
bash run_native.sh data --mix-dir /data/corpora/OLMoE-mix-0924 --tokenizer /data/tokenizers/OLMoE-1B-7B-0924
```

每个方案在首次更新后写一份完整 checkpoint；此后默认每 30 分钟在下一个优化器更新边界保存。写盘使用暂存目录、逐 rank 分片与 RNG、完整性标记和原子发布，只在发布成功后清理旧代。默认保留最近两代，因此保存时需容纳两代已完成分片加一代临时分片。按 6,919,161,856 个参数计算，仅 FP32 主权重和 AdamW 两份矩，每代约 77.3 GiB；五个格式均保留两代时，这三类张量约 773 GiB，另需暂存和其他开销，建议先安排约 1 TiB 可用持久盘。用 `status` 查看本机单代实际大小。共享盘要支持 POSIX 锁、fsync 及同文件系统 rename。全模型各格式的权重和 AdamW 状态各自占盘，建议按实际测得的分片容量预留。

启动命令接受 `WINDOW_HOURS`、`SAVE_MINUTES`、`EXIT_MARGIN_MINUTES`、`KEEP_CHECKPOINTS`。默认窗口 6 小时，提前 20 分钟准备退出，并根据本窗口内已测写盘时间增加余量。若任务已经开始计费，请填还剩的可用时长。硬停电或 SIGKILL 只能恢复到最近一次写完的快照。主动释放 GPU 前可用 `stop`，等待输出 `PAUSED at committed update`。若中途退出验证，重启会补算未完成的到期验证。每次再申请资源后重跑同一条命令；`all` 对五种格式合用一个窗口并从尚未完成的轨迹继续。

续训恢复模型分片、AdamW 一二阶矩、每 rank RNG、更新计数和下一个 token 位置；学习率由原计划和恢复步数重新计算。保持相同代码、框架版本、训练参数、GPU 数量和优化器卸载模式。可跨节点访问同一份持久盘，或在停训后完整迁移数据、整个方案目录和环境。不同 GPU 架构的内核可能产生数值差异，比较五个格式时尽量用相同型号。旧 V100 实验可继续用原目录和原代码续训。

默认结果在 `$OLMOE_WORK/runs/olmoe0924-native-mix-100663296/seed6198/`。各格式目录保存 metrics.jsonl、evaluation.jsonl、run.json 和 checkpoints/。同一 seed 目录的 summary.csv 包含各自格式验证 CE、PPL，以及与同条件 MXFP8、BF16 的配对差。验证日志中的 valid_tokens 是预测目标数。

可在包根目录运行 `python -m unittest discover -s tests -v`。旧 V100 命令详见 [README_V100.md](README_V100.md)。

## 训练时采集误差、偏差及 KL

原生启动脚本默认开启采集。仍运行 `bash run_native.sh all`，或逐条运行 `train <格式>`。报告在同一个 seed 目录下，由 `bash run_native.sh report` 生成 `summary.csv`、`diagnostics.xlsx` 和 `diagnostics.html`。XLSX 包含全部已提交的观测，HTML 默认显示总体和近几步，可展开最近采样步的模块明细。若只需要总体逐步误差 CSV：

```bash
root="$OLMOE_WORK/runs/olmoe0924-native-mix-100663296/seed6198"
"$PYTHON_BIN" diagnostic_report.py --root "$root" --csv
```

| 指标 | 时点与样本 | 基线与数值口径 |
|---|---|---|
| 训练总 loss、CE、PPL | 每个优化器更新，包含所有 rank 和全部梯度累积 microbatch | CE 按有效预测 token 计权，PPL = exp(CE)，总 loss 另含加权路由正则 |
| 验证 CE、PPL | 每个验证步，遍历配置的验证 token | 各方案用自己的训练格式推理 |
| ULP 均值、相对绝对误差均值、绝对误差均值、方差留存率、E[Δ]、五类符号 | 第 1 步、每 64 步及最后一步，取当步首个 microbatch，各 rank 参加 | 候选沿自身训练轨迹取当前 BF16 操作数，BF16 基线用同一操作数做 GEMM。两者最终转 BF16 之前，取 FP32 输出算 Δ = 候选 − BF16，使用 FP64 汇总 |
| 跨步累计 E[Δ] | 从首个有记录的采样步到当前采样步 | 累计有符号误差和 / 累计入样元素数。每条观测只计一次，空档步不插值。其余误差和符号只逐步报告 |
| GEMM 分类和小值分段 | 按注意力 q/k/v/o 与专家 up/gate/down 及 FWD/dX/dW 汇总；小值表仅含 FWD、dX | 每次 GEMM 入样坐标按参考绝对值排序，划为 0–10%、10–30%、30–50%、50–70%、70–100%。符号五类以参考非零值为分母，另列参考为零的计数 |
| 权重直方图 KL | 最多 8 个对齐验证步，包含终点；每个参数族最多 65,536 个固定权重坐标 | 比较同 seed、同步数下 BF16 与候选独立训练出的前向权重。共用有符号分箱，含零箱和两侧尾箱，每箱加 0.5 计数 |
| 下一 token KL | 与权重 KL 同步；每次固定 16 个验证预测位置 | 计算 KL(BF16 训练及推理模型 ∥ 候选训练及同格式推理模型)，在每个入样位置对完整词表求和，再对位置取均值 |

默认完整模型采样第 0、7、15 层和每层第 0、21、42、63 号专家（均从 0 开始编号）；注意力采样不受专家筛选影响。每个被观测 GEMM、每个 rank、每个方向最多取 1024 个输出坐标。相同的种子、rank、模块、方向和输出形状使用相同坐标。额外的 BF16 参考 GEMM 只在选中的调用上执行；BF16 自对照复用原输出。dW 是当前 microbatch 中单 rank、通信和裁剪之前的 GEMM 输出。报告的总体均值以实际入样坐标数计权，同时列出调用数和被观测输出的完整元素数。上述采样只支持对监测范围作结论。

**空间预算**：算子参考输出在设备内统计后释放，只写压缩的分组误差和、样本数、矩和计数。权重只保存直方图。为了让 BF16 可以在候选之后训练，KL 快照会保留少量预测位置的完整词表 FP32 对数概率。默认每快照该数组原始大小为 `16 × 50,304 × 4 = 3,219,456` 字节，五种格式各 8 次合计约 123 MiB，另加直方图、算子摘要、元数据和报告。诊断不额外保存任何模型或优化器 checkpoint。原来每代 checkpoint 的磁盘预算另计。

启动前可以调整 `DIAG_EVERY`、`DIAG_ELEMENTS`、`DIAG_LAYERS`、`DIAG_EXPERTS`、`KL_SNAPSHOTS`、`KL_POSITIONS` 和 `KL_WEIGHT_SAMPLES`。层和专家接受 `auto`、`all` 或逗号分隔的编号。`DIAG_EVERY=1` 可逐次更新采算子，仍只取每次更新的首个 microbatch。`DIAG_EVERY=0` 关闭算子，`KL_SNAPSHOTS=0` 关闭 KL。不同格式配对时使用一致设置，后续各个训练窗口沿用同一套设置。默认的 KL 采样优先复用已有验证步，第 1 步另做一次验证；实际步号写入 `diagnostic_config.json`。只想降低磁盘消耗时优先减小 KL 快照数或验证位置数。例如从新实验的第一个窗口开始使用：

```bash
export KL_SNAPSHOTS=4 KL_POSITIONS=8
WINDOW_HOURS=6 bash run_native.sh all
```

**从上一版升级**：已有任务先完成当前窗口的保存并退出，再使用此版本代码和原 OLMOE_WORK、原参数重新启动。在上一版正式发布的 native 训练基础上，框架校验原训练代码指纹和运行配置，并沿用旧 checkpoint。此前日志中的 CE/PPL 仍可汇总；新的算子观测只覆盖之后实际采到的步。终点检查点仍在时，可在重启后补该步的 KL 验证。恢复会裁剪落在恢复步之后的算子与 KL 文件，报表只纳入最近完整训练 checkpoint 以内的记录。跨机器迁移时，一同保留方案目录内的诊断配置、摘要和 KL 文件。
