# 在单机 8×V100-16GB 上从头训练 OLMoE，比较 FP4 3MM 与 MXFP8

这套脚本用同一份随机初始化、同一批 token 和同一训练日程，分别训练 BF16、MXFP8、HiF4、NVFP4、NVINT4 五条轨迹。正式实验采用 AllenAI 的 **OLMoE-1B-7B-0924 原版尺寸**，每条轨迹训练 8,388,608 个预测目标。V100 上以 FP32 实算矩阵乘，软件模拟 BF16 舍入、低精度量化和残差补偿。实验能比较早期预训练的数值质量，原生低精度硬件的吞吐需要另行测量。

建议按 `install → check → smoke → data → accept → all` 的顺序执行，中途用 `status` 查看资源，最后用 `report` 重建结果表。**原版运行所需的 GPU 峰值、主机可用内存、写盘峰值和每步时间，均以你的机器跑出的验收记录为准。** 公开远程语料分片的流式读取需要在可连 Hugging Face 的机器上验证；本地 JSONL、压缩分片和分词打包流程已验证。开发时在 CPU 上用指定版本的 DeepSpeed 跑通了 tiny HiF4 训练、分片保存、新进程恢复至第 4 步和双格式验证。8×V100 上原版的性能、显存与分片恢复仍待实机验收。

## 1. 准备专用环境

在解压后的目录中执行以下命令。默认解释器来自克隆的新环境。默认工作目录存放数据、扩展缓存和五条轨迹的分片，宜放在容量足够的本地磁盘。八张卡均在同一台主机，训练流量走机内互联，无需使用节点间的 1 GbE。

```bash
cd "$HOME"
tar -xzf OLMoE_V100_Pretrain_R2.tar.gz
cd ${HOME}/olmoe_v100
/root/anaconda3/bin/conda create -y -n lz-olmoe --clone lz
export PYTHON_BIN=/root/anaconda3/envs/lz-olmoe/bin/python
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OLMOE_WORK=${HOME}/olmoe-work
export RUN_NAME=olmoe0924_pilot8m
mkdir -p "$OLMOE_WORK"
"$PYTHON_BIN" -c 'import sys,torch; print(sys.executable, sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())'
nvidia-smi topo -m
df -h "$OLMOE_WORK"
free -h
bash run.sh install
bash run.sh check
```

安装入口按 **Python 3.10、torch 2.8.0+cu126** 检查克隆环境，再安装 Transformers 4.51.3、Accelerate 1.10.1、DeepSpeed 0.17.6 等依赖。若克隆后版本与此不同，先为新环境准备匹配的 PyTorch，再安装其余依赖。V100 的架构标识是 `sm_70`。若需调整工具链，检查 `command -v c++`、`command -v nvcc`、`nvcc --version` 和 `CUDA_HOME` 指向的实际目录。PyTorch 的 CUDA wheel 与本机扩展编译使用的 toolkit 有各自的版本。[PyTorch 官方安装版本表](https://pytorch.org/get-started/previous-versions/)

`check` 先单进程测试 BF16 舍入与 FP32 矩阵乘，构建或加载 CPUAdam 并实际更新一次 FP32 参数，再启动八个进程核对 NCCL 的 all-reduce、all-gather、reduce-scatter 结果。首轮扩展编译可耗时数分钟，缓存默认在 `$OLMOE_WORK/torch_extensions`。离线安装可事先在联网机器按相同 Python/平台准备所需 wheel，并在执行 `install` 前设置指向本地 wheel 目录的 `PIP_NO_INDEX=1`、`PIP_FIND_LINKS`。

## 2. 先验证八卡保存与恢复

```bash
bash run.sh smoke
```

`smoke` 使用两层、宽度 64、每层 4 专家选 2 个的 tiny 模型、合成 token、HiF4 3MM 和八卡 ZeRO-3。第一次运行在第 2 个优化器更新后保存并退出。第二次重新启动八个进程，要求读取已有检查点，训到第 4 步并验证。保存目录为 `$OLMOE_WORK/runs/smoke/seed42/hif4_thr_3mm`。这一步用于发现 NCCL、CPUAdam、动态专家参与、保存和恢复的环境问题。原模型每层要聚集 64 个专家，需继续做第 4 节的原版验收。

## 3. 准备并冻结训练、验证数据

**有网络时**，运行以下命令。脚本用官方 OLMoE tokenizer，从 OLMoE-mix-0924 的固定修订 `1e44595eaffc7491dfab23947ea4d5a62b33aff3` 的 DCLM 组分顺序流式读取足够训练与验证的文档。这个 pilot 只采 DCLM，不能代表官方全量混合语料的分布。[官方数据集](https://huggingface.co/datasets/allenai/OLMoE-mix-0924) · [官方 tokenizer](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5)

```bash
bash run.sh data
```

**训练机离线时**，最省事的方式是在联网机器运行同样的 `data` 命令，把得到的 `train.bin`、`valid.bin`、`manifest.json` 一起拷到训练机的 `$OLMOE_WORK/data/pilot8m/`。训练启动时会重新核对 token 数和二进制 SHA-256。也可预先取得官方 tokenizer 文件，再用自己的 UTF-8 JSONL 文本离线制备。每行是一条含字符串字段 `text` 的记录，例如 `{"text":"一篇完整文档。"}`，支持普通 JSONL、gzip、zstd。

```bash
# 在联网机器下载 tokenizer 到可复制的目录
hf download allenai/OLMoE-1B-7B-0924 \
  --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 \
  --include 'tokenizer.json' 'tokenizer_config.json' 'special_tokens_map.json' 'config.json' \
  --local-dir /path/to/olmoe-tokenizer

# 将 tokenizer 和本地语料放到训练机后执行
bash run.sh data --input /path/to/part-00.jsonl.zst /path/to/part-01.jsonl.gz \
  --tokenizer /path/to/olmoe-tokenizer
```

数据制备按去除首尾空白后的完整文档做带 seed 的内容哈希，去掉重复文档，将约 1/50 的哈希桶分配给验证集。各集合内部按输入顺序编码，文档末尾加 EOS 50279，并连续拼成 token 流。最后一篇可按预算截断。训练取定长序列，标签为右移一位的 token，无动态 padding。默认 seed 42，训练和验证分别存储 8,388,609 和 131,073 个小端 uint16 ID，各多出的一个 ID 用于末尾标签，两份二进制共约 16.25 MiB。语料或 tokenizer 配方变更时使用新的工作目录，避免覆盖已有实验依赖的 `pilot8m`。

## 4. 按原版尺寸验收资源

正式模型总参数 **6,919,161,856**。模型有 16 层、隐藏宽度 2048、16 个注意力头和 16 个 KV 头，每层 64 个宽度 1024 的 SwiGLU 专家，每个 token 选 8 个。词表投影大小 50,304，输入嵌入和输出头独立。按公共参数加每层被选的 8 个专家计算约 1.282B 活跃参数；训练、优化器和检查点需容纳全部 6.919B 参数。构建直接使用随机参数与架构配置，数据准备只下载 tokenizer。[官方配置](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/6d84c48581ece794365f2b8e9cfb043c68ade9c5/config.json) · [OLMoE 项目](https://github.com/allenai/OLMoE)

```bash
bash run.sh accept bf16
bash run.sh accept mxfp8_train
bash run.sh accept hif4_thr_3mm
bash run.sh accept nvfp4_dy_ts_ue5m3_3mm
bash run.sh accept nvint4_dy_ts_ue5m3_3mm
```

每条命令顺序独占同一台机器，在完整 1024 步训练日程的第 32 步保存，对应 **262,144 个预测 token**。建议先完成 BF16 和 HiF4 验收，确认资源余量再继续其他格式。第 32 步用于量化资源与检查点开销，首次正式验证在第 256 步。观察 rank 0 输出的参数数目、每步日志及保存是否正常。可在另一个终端切到项目目录，使用同一工作目录和实验名执行 `status`，它列出各方案当前步数、最近至多 16 步的训练中位 token/s、该窗口的 reserved 显存峰值、剩余纯训练小时数与最新完整一代的文件容量。下列例子假设两个终端都已设置第 1 节的环境变量。

```bash
bash run.sh status
root="$OLMOE_WORK/runs/$RUN_NAME/seed42"
tail -n 5 "$root/hif4_thr_3mm/metrics.jsonl"
cat "$root/hif4_thr_3mm/checkpoints/latest"
du -sh "$root"/*/checkpoints/step-*
df -h "$OLMOE_WORK"
free -h
nvidia-smi
```

| 资源 | 如何估算与验收 |
| --- | --- |
| GPU | FP32 ZeRO-3 参数分片平均约 3.22 GiB/卡。动态路由的整个稀疏 MLP 标为 ZeRO-3 leaf，每次需在参与卡上聚集该层全部专家，该层专家原始 FP32 权重约 1.50 GiB。梯度、通信、激活、量化与残差临时张量还会占用显存。`metrics.jsonl` 记录每步所有 rank 的最大已分配与缓存显存，结合 `nvidia-smi` 观察总占用。 |
| 主机 | 单机八个进程共同使用 CPUAdam，FP32 主权重及 Adam 的两个矩仅按 12 字节/参数就约 77.3 GiB。实际还包括梯度、缓冲、序列化与其他进程。即使主机标称约 250 GB，也要看 `MemAvailable` 在建模、首次更新、写盘和恢复期间的低点。 |
| 磁盘 | 以原版第 32 步实测的**最大完整一代大小**记为 D，tiny 的检查点不能用于外推。单代 ZeRO-3 状态可能超过 77.3 GiB。每方案保留最近两代，新一代写完后才清理最旧一代。五条轨迹顺序运行时，检查点峰值按 **11 × D** 预算，同时给数据、扩展缓存、日志、文件系统和可能中断的临时写入留余量。若 D 为 95 GiB，仅检查点就要 1045 GiB。按 1 TiB 以上规划，最终以实测决定。 |
| 时间 | 观察各方案热身后的 `tokens_per_second`。单方案剩余纯训练秒数约为 `(1024 − 已完成步数) × 8192 / 实测 tokens/s`；另加评估、写盘和重启加载时间。各方案分别测量。 |

## 5. 跑完五条配对轨迹并恢复

```bash
bash run.sh all
bash run.sh report
```

`all` 依次处理 BF16、MXFP8、HiF4、NVFP4、NVINT4，自动从各自最新的完整检查点继续到第 1024 步，再生成汇总。已完成的方案会跳过。保留现有工作路径和 `RUN_NAME`，第 32 步验收结果会衔接到第 33 步。要单独续跑某种格式或让运行中的训练安全暂停，可用下面的命令。

```bash
bash run.sh train hif4_thr_3mm
# 在另一个终端请求当前这条轨迹保存并退出
bash run.sh stop hif4_thr_3mm
# 等原进程完成写盘并退出，再执行
bash run.sh train hif4_thr_3mm
```

`stop` 写入停止请求，训练在优化器更新边界保存后退出。每代包含模型与优化器分片以及各 rank 的 RNG 状态。`committed.json` 记录文件名和大小，启动时只选择与当前实验匹配的完整代。训练脚本、精度实现、数据哈希、模型、批次、步数及软件版本等参与运行身份检查。更改实验条件就使用新的 `RUN_NAME`；改变语料还需新数据目录。意外退出后从最近已提交的一代重放后续更新。训练进程写盘时应等待其自然退出。

| 正式配置 | 值 |
| --- | --- |
| 并行与优化器 | 单机 8 进程 ZeRO-3，分片初始化和 FP32 通信，AdamW 优化器卸载到 CPU，按 `use_reentrant=True` 进行激活重计算；单设备 plain 测试使用 non-reentrant |
| 更新 | 序列长度 256，每卡每个微批 1 条，梯度累积 4 次，每次更新 8,192 个预测 token |
| 学习率 | 峰值 3×10⁻⁴，约 3% 步数线性预热，再按余弦衰减到峰值的 10% |
| 优化器参数 | β₁ 0.9、β₂ 0.95、ε 10⁻⁸，权重衰减 0.1，梯度范数裁剪 1.0 |
| 训练与评估 | seed 42，1024 次更新。评估和保存间隔默认均为 256 步。每次评估每卡 64 个微批，共 131,072 个固定验证目标 |

如需缩短原版训练在意外中断后要重做的时间，可设置 `SAVE_EVERY=64`（默认 256）。保存耗时随频率增加，每方案仍只保留最近两代，验证日程照常。若要比较多个训练种子，可以为整组运行设置新的 `TRAIN_SEED`，例如以下命令会在同一份已打包的数据上训练新的五条轨迹，并写到同一 `RUN_NAME` 下的 `seed43/`。数据制备的哈希划分种子独立于这个训练种子。

```bash
TRAIN_SEED=43 bash run.sh all
TRAIN_SEED=43 bash run.sh report
```

## 6. 量化范围与三项补偿

每层 Q、K、V、O 四个投影和全部专家的 gate、up、down 三个投影使用被测格式。原版共有 64 个可切换的注意力投影、3072 个可切换的专家投影。对于这些投影，前向 `X Wᵀ`、输入梯度 `dY W`、权重梯度 `dYᵀ X` 分别沿各自 GEMM 的逻辑 K 维分组。专家路由 gate 和模型输出 lm_head 的线性乘法始终采用模拟 BF16，注意力的 `QKᵀ` 与 `P V` 同样采用 BF16 输入和输出边界。主参数、优化器和 GEMM 累加使用 FP32；softmax、归一化等按代码中的 FP32 路径执行。

| 方案名 | 投影 GEMM 对应的数值策略 |
| --- | --- |
| `bf16` | 操作数先舍入 BF16，在 FP32 中相乘及累加，线性输出或梯度再舍入 BF16。 |
| `mxfp8_train` | 每 32 个值一组，E8M0 的 2 的幂刻度向上覆盖 amax/448，元素为 E4M3。前向和两个反向各做一次矩阵乘，dY 同样用 E4M3。 |
| `hif4_thr_3mm` | HiF4 阈值方案，每 64 个值一个主刻度，每 8 个、4 个值分别选择微刻度。主项和残差分别量化，执行三项矩阵乘。 |
| `nvfp4_dy_ts_ue5m3_3mm` | 每 16 个值用 UE5M3 组刻度，元素为 E2M1。反向 dY（含转置）另用整个操作数的 FP32 tensor scale，dY 残差复用该 tensor scale、重算组刻度。 |
| `nvint4_dy_ts_ue5m3_3mm` | 同上面的分组、刻度、dY 策略和三项补偿，元素改为对称整数 −7 至 7。 |

对于每次逻辑乘法 `A @ B`，A₀、B₀ 为主项量化后重构的值。两侧分别以 BF16 精度计算原值和主重构之间的残差，再量化得到 A₁、B₁。3MM 按 `(A₀ @ B₀ + A₀ @ B₁) + A₁ @ B₀` 累加，省略二阶残差乘积。每个线性层的前向、输入梯度和权重梯度都按同一规则执行；这里的 “3MM” 指**每个 GEMM 的三项**。NV 方案名描述本实验指定的 UE5M3 与 dY 策略，结论需连同这组细节报告。

## 7. 用验证损失判断能否对标

结果位于 `$OLMOE_WORK/runs/$RUN_NAME/seed42/`。每个方案目录含 `run.json`（条件、数据与代码指纹）、`metrics.jsonl`（每步训练 CE、router 辅助损失、吞吐与显存）、`evaluation.jsonl`（验证结果）以及 `checkpoints/`。`bash run.sh report` 在 seed 目录生成 `summary.csv`，并打印每种格式在各评估步的结果。

训练优化的目标为下一 token 的交叉熵加 `0.01 × router_aux_loss`。报告中的 CE 是按有效目标 token 加权的纯语言建模损失，PPL 为 `exp(CE)`。每条轨迹在相同验证 token 上做两种前向。

| CSV 指标 | 如何解读 |
| --- | --- |
| `bf16_eval_ce`、`bf16_eval_ppl` | 把训练好的权重统一切到模拟 BF16 再评估。优先用这组数判断各训练格式留下的权重质量。 |
| `own_eval_ce`、`own_eval_ppl` | 以训练时的格式做验证前向，反映该组权重搭配自身计算格式的表现。BF16 轨迹只需一次前向。 |
| `delta_ce_vs_mxfp8` | 同步数、相同数据和训练条件下，当前方案的统一 BF16 验证 CE 减去 MXFP8 的统一 BF16 验证 CE。正值表示当前方案损失更高。 |
| `delta_ce_vs_bf16`、`delta_ppl_vs_bf16` | 同条件、同一步、统一 BF16 评估下，当前方案与 BF16 训练轨迹的差值。 |
| `comparison` | 查看是否已匹配同条件 MXFP8。只有匹配成功的行参与差值判断，缺少基线时保留原始指标。 |

可在开跑前把“对标”写成可检验的容忍差，例如末步允许 **ΔCE ≤ 0.01 nat/token**，对应 PPL 比值不超过 `exp(0.01) ≈ 1.01005`。这只是可选实验标准，需要按你能接受的质量差距设定。对照 256、512、768 和 1024 步的 CE 差值及两种验证方式，避免只报一个偶然交叉点。单种子、8.39M token 能回答这套原版架构在当前预训练早期预算上的表现；若要推广到更长训练或其他模型，需增加配对种子和 token 预算，并给出差值的波动范围。
