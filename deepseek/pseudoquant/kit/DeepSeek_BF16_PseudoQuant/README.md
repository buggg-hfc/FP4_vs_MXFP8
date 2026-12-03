# DeepSeek BF16 共同输入伪量化回放

用同一份真实 BF16 操作数回放四种低精度方案，分别与同位置的 BF16 输入、FP32 矩阵乘参考比较。输入为现有 DeepSeek Schema 2 的 BF16 分卷，覆盖其实际采集的 step 1、15、30，8 个 rank，10 层，4 个组件。实测 MXFP8 训练轨迹不参与计算。只含直方图、单侧统计或一维随机样本的旧报告无法恢复逐坐标误差。

## Ubuntu CPU 运行

使用能够在 CPU 上反序列化这批 .pt 的现有 Python 环境。需要 Python 3.10+、PyTorch、NumPy，以及 python-zstandard 或系统 libzstd。CPU 模式适用于原始对照和独立复核；下节提供 V100 的并行运行方式。源码及其数值版本校验随包提供。

```bash
cd /data/lz/jia_austin_data
unzip -q DeepSeek_BF16_PseudoQuant.zip
cd DeepSeek_BF16_PseudoQuant
python3 verify_formats.py
python3 run_pseudoquant.py --plan --workers 7 --blas-threads 8
nohup python3 -u run_pseudoquant.py --workers 7 --blas-threads 8 \
    >> /data/lz/jia_austin_data/deepseek_pseudoquant.log 2>&1 &
tail -f /data/lz/jia_austin_data/deepseek_pseudoquant.log
```

默认读取 `/data/lz/jia_austin_data/DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30`。默认结果目录为 `/data/lz/jia_austin_data/deepseek_bf16_pseudoquant`。两个路径分别可用 `--root` 和 `--out` 设置。旧的 BF16-only 原值统计是独立任务；若仍在运行，要为两个任务分开预留 CPU 和内存。

如果想先拿到第一份完整的 dW 跨步误差，用四种方案回放一个位置，保留全部 1、15、30 步。下面提供单独的输出目录，便于全量任务独立续跑。

```bash
python3 -u run_pseudoquant.py \
  --layers 0 --ranks 2 --components attn.wq_a --steps 1,15,30 \
  --directions dW --skip-operand-stats --workers 1 --blas-threads 8 \
  --out /data/lz/jia_austin_data/deepseek_pq_dw_one
python3 show_dw_delta.py --out /data/lz/jia_austin_data/deepseek_pq_dw_one --step 30 --complete-only
```

## 8 张 V100 的 GPU 运行与验收

GPU 模式把 BF16 捕获提升为 FP32，用 FP32 重构低精度主项和残差。在配方要求 BF16 舍入的边界，用 FP32 位模式实现最近偶数舍入。参考 GEMM、方案 GEMM 和三项乘积的相加使用 FP32。设置 `--stats-device cuda`（CUDA 回放的默认设置）后，张量分布、配对误差和逐坐标 FP64 时间累加使用工作卡。显存允许时，每组操作数、主项、残差和输出留在同一张卡。较大矩阵保留完整 GEMM 归约维，沿其他维度分块。部分有界样本统计、元数据、分卷解压、读取 .pt 和报告写入仍使用 CPU。每个工作进程绑定一张卡，各卡可以同时处理不同的层、rank 或组件。输入 rank 是采集端的 rank，与运行时卡号独立。

给 `--gpus` 传 `CUDA_VISIBLE_DEVICES` 内的逻辑编号。例如物理卡 4、7 对程序可见时，逻辑编号为 0、1。GPU 模式使用 `--carrier fp32`。需要在能读取这批数据、且其 CUDA 版 PyTorch 可在 V100 上执行 FP32 计算的环境中运行。

~~~bash
cd /data/lz/jia_austin_data
mkdir -p pq_gpu_stats_release
unzip -oq DeepSeek_BF16_PseudoQuant.zip -d pq_gpu_stats_release
cd pq_gpu_stats_release/DeepSeek_BF16_PseudoQuant
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -c 'import torch; print(torch.__version__, torch.version.cuda); print([(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())])'
~~~

先单独验收、查看数值差异，用 `--validate-only`。下例让八张卡都跑固定输入，并在第一张选中卡上对照第 0 层、rank 2 的真实 `attn.wq_a` 三个采样步。指令结束后即可检查两个 JSON。只想单独检查显卡时，`python3 verify_gpu.py --gpus 0,1,2,3,4,5,6,7` 可以在没有分卷的机器上执行固定输入对照。

~~~bash
CHECK=/data/lz/jia_austin_data/deepseek_gpu_stats_check
python3 -u run_pseudoquant.py --device cuda --gpus 0,1,2,3,4,5,6,7 \
  --profile sft-v2 --carrier fp32 --blas-threads 6 --validate-only \
  --layers 0 --ranks 2 --components attn.wq_a --steps 1,15,30 --out "$CHECK"
python3 show_gpu_validation.py --out "$CHECK" --step 30
~~~

验收分别生成 `gpu_validation.json`（每张逻辑卡的固定输入结果）与 `gpu_capture_validation.json`（所选第一张卡的真实数据结果）。通过时两份文件的顶层 `status` 都为 `passed`。一次失败的实际日志或进度文件应和同次启动的报告一起查看。两侧量化重构结果以 FP32 位模式逐元素比较，包含正零和负零。FP32 GEMM 的测试同时检查逐元素舍入误差范围与相对 L2 ≤ 2×10⁻⁵。累计误差用各步参考及方案的舍入误差范围之和做逐坐标比较，并核查同一张累计矩阵的五项统计；两边的累计张量都接近零时，报告中的相对差异可能被放大。

真实数据探针在同一层、rank、组件、专家及 microbatch 中选择所有请求步的非空有限裁剪。常规三方向探针最多取 67 个 token、69 个输入特征、71 个输出特征，张量级 scale 由各自对照的同一 dY 裁剪计算。另有一个 dW 窄输出探针，首个采样步最多保留 32768 个 token 的 K 维，报告记录原始和实际 K、是否保留全 K。完整生产任务对整个局部 dY 取 scale。结果只证明所检案例的通过情况。

全量命令包括数值验证。每张选中的卡先和 CPU 数值实现运行相同的固定输入。随后从真实 BF16 分卷取样再比较，验证通过才调度正式回放。检查报告保存在本次 GPU 输出目录，失败时请检查失败对象、格式、步号及实测偏差。

如果旧版在 8 张 V100 的 `nvint4_dy_ts_ue5m3_3mm/fwd/step=1/whole/operand0.0` 上报告 30 个位差，首个为 `(11,16)`，请重新解压本包。GPU 上的 NVINT4/NVFP4 分组和 dY 张量尺度均使用同设备 FP32 张量作除数，以与 CPU 的直接除法对齐。单张卡可先运行 `python3 verify_gpu.py --gpus 0 --profile sft-v2 --carrier fp32`，这项固定输入检查可以独立于分卷运行。基础数值验收包含触发上述差异的 UE5M3 舍入中点、两种 dY 张量尺度和 NVFP4 的分组尺度。真实采集的数值验收仍通过上面的 `--validate-only` 完成。

### 真实 dW 样本的 ULP 分箱校验失败后接续

如果 `capture/stats/nvint4_dy_ts_ue5m3_3mm/pair/charts.error_ulp_hist.x.0` 在第 5 层、rank 5、`attn.wq_a` 报告 0.000244140625 和 0.0001220703125，这两个数分别对应最小非空分箱的下界 2⁻¹² 和 2⁻¹³。此校验把同一对已生成的 FP32 张量交给两套统计实现。分箱及计数需要完全相同。此版本用 IEEE 指数位构造 BF16 ULP 的缩放因子及误差分箱。全量统计与采样统计沿用相同的 ULP 单位。启动时额外检验 1,528 对横跨分箱边界的 FP32 输入。

将 `DeepSeek_BF16_PseudoQuant_GPU_stats_v4.zip` 保存到 `/data/lz/jia_austin_data/`，在此前运行回放的环境下执行：

~~~bash
(
  set -e
  cd /data/lz/jia_austin_data
  unzip -oq DeepSeek_BF16_PseudoQuant_GPU_stats_v4.zip -d pq_gpu_stats_v4
  bash pq_gpu_stats_v4/DeepSeek_BF16_PseudoQuant/resume_after_ulp_fix.sh
)
tail -f /data/lz/jia_austin_data/deepseek_pseudoquant_gpu_fast_ulpfix.log
~~~

脚本从原始 `deepseek_bf16_pseudoquant_gpu` 导入成功位置，在新目录 `deepseek_bf16_pseudoquant_gpu_fast_ulpfix` 写结果。首个有待处理位置的批次同时暂存目标样本，验收使用第 5 层、rank 5 的 `attn.wq_a`，随后在本批上继续回放。校验详情在新输出目录的 `gpu_capture_validation.json`。如分箱仍有差异，其中的 `ULP probe` 列出有差异的分箱计数，遇到逐元素归类差异时还列出最多四组 FP32 输入位模式及两侧结果。

### 从旧版八卡任务接续

先将新压缩包下载到数据目录，按上文解压到单独的 `pq_gpu_stats_release`，运行下面的命令。旧任务可以先继续运行，准备交接时再执行停止命令。脚本给持有指定输出目录锁的回放主进程发 TERM，并等待它释放锁。原任务可能要等正在执行的位置结束。

~~~bash
BASE=/data/lz/jia_austin_data
OLD="$BASE/deepseek_bf16_pseudoquant_gpu"
NEW="$BASE/deepseek_bf16_pseudoquant_gpu_fast"
cd "$BASE/pq_gpu_stats_release/DeepSeek_BF16_PseudoQuant"
bash pause_old_replay.sh "$OLD"
~~~

等上一条命令成功返回，再启动新版。每个位置对应一个层、采集 rank 和组件。启动时导入旧任务已经完整写入且图表齐全的位置。尚在途中的位置按检查点实际状态处理。导入过程检查旧版代码版本、BF16 输入签名、数值配方等；源任务使用的非默认 `--root`、步骤、方向等选择请沿用。旧版已完成位置的 `statistics_device` 为 `cpu`，新版补算的为 `cuda`，两者的 GEMM 都在 GPU 上。

~~~bash
nohup python3 -u run_pseudoquant.py \
  --device cuda --stats-device cuda --gpus 0,1,2,3,4,5,6,7 \
  --profile sft-v2 --carrier fp32 --workers 8 --blas-threads 6 \
  --gpu-tile-mib 128 --gpu-temporal-mib 512 \
  --reuse-from "$OLD" --out "$NEW" \
  >> "$BASE/deepseek_pseudoquant_gpu_fast.log" 2>&1 &
tail -f "$BASE/deepseek_pseudoquant_gpu_fast.log"
~~~

全新运行可省略 `--reuse-from "$OLD"`。上述命令包含开跑前的 CPU/GPU 数值对照。固定输入在所选各卡上验证，如有待计算位置，第一批数据还会用真实 BF16 在第一张工作卡上对照。生产回放只跑所选计算后端。已导入的数据与新计算的数据汇总到同一份报告。同文件系统优先用硬链接复用图表，中断后可在同一新版结果目录使用相同命令继续。

### 查看进度、显存和结果

~~~bash
cat "$NEW/summary.json"; echo
cat "$NEW/progress/cuda-0.json"; echo
nvidia-smi dmon -s pucm -d 2
~~~

`summary.json` 给出当前批次、已完成位置和本次导入数。读取分卷时还显示读取的压缩字节和暂存成员数。计算阶段 `progress/cuda-0.json` 到 `cuda-7.json` 约每 15 秒更新，记录本位置的层、rank、组件、专家、步、方案、当前阶段及 `phase_seconds`。其中 `raw` 为原值分布，`pair` 为配对误差，`temporal` 和 `temporal_profile` 为逐坐标累加与最终分布，`write` 包含图表写入。阶段耗时是工作进程视角的墙钟时间，异步 CUDA 运算的等待可能记在后续阶段。

每张卡使用一个进程，8×6 为 56 CPU 的机器预留部分线程给读取与调度。`--gpu-temporal-mib 512` 为每进程的逐坐标累加缓存预算，有额外保留空间；空间紧张时，累加缓冲转存 tmpfs，更新和归约仍分块在卡上完成。常规持久盘只存验证、统计、图表和检查点。完成后的比较页面和累计误差表为 `$NEW/report/index.html` 和 `$NEW/report/e_delta.csv`。计算期间已提交位置可用下列命令查看。

~~~bash
python3 show_dw_delta.py --out "$NEW" --step 30 --complete-only
python3 show_gpu_validation.py --out "$NEW" --step 30
~~~

## 量化与 GEMM

默认 `--profile sft-v2 --carrier fp32` 使用 OLMoE SFT v2 的数值仿真配方。输入取同一个 BF16 矩阵，沿 GEMM 的 K 维分组。重构主分量和残差后做 FP32 乘加。参考计算用相同 BF16 输入转 FP32 做 GEMM。源文件 SHA-256 与归档名在 `pq_vendor/SOURCE.json` 以及运行的 `configuration.json` 中。

| 方案 | 组大小 | 局部矩阵乘 |
|---|---:|---|
| mxfp8_train | 32 | E4M3FN 和 E8M0 块 scale，1 次矩阵乘 |
| hif4_thr_3mm | 64 | 64/8/4 分级缩放、阈值版本 HiF4，3 次矩阵乘 |
| nvint4_dy_ts_ue5m3_3mm | 16 | 有符号整数量化、UE5M3 组 scale，3 次矩阵乘 |
| nvfp4_dy_ts_ue5m3_3mm | 16 | E2M1、UE5M3 组 scale，3 次矩阵乘 |

3MM 的顺序为主×主、主×残差、残差×主。残差由原值和重构主值都转 BF16 后相减得到，再以自身重新拟合的组 scale 量化。两条 NV 方案仅对反向运算中的 dY 使用 FP32 张量级 scale；同一局部密集或单专家 dY 的残差复用其主值的 tensor scale。

支持 `--profile h20-r2 --carrier fp32` 按 H20 R2 源实现重放；它和 SFT v2 对某些缩放的运算次序有细微差别。`--profile sft-v2 --carrier bf16-round-fp32` 可模拟 SFT 原生 BF16 路径的操作数写回舍入，再以 CPU FP32 矩阵乘累计。CPU 与 GPU 后端实现、线程归约及最终舍入可带来数值差异。选用不同配方或统计范围时使用独立结果目录。

前向计算 Y，Dgrad 计算 dX，Wgrad 先计算 dY 转置乘 A，再转回捕获 W 的原始坐标 [输入通道, 输出通道]。专家操作数按全局专家号和有效 token 区间拆开，排除容量尾部；已确认本步路由到零个 token 的专家，dW 为同形状全零张量。结果为局部模块、rank、microbatch 的反向乘积，未做跨 rank 全局梯度合并。没有捕获的 bias、优化器、完整 logits、模型下游准确率和 next-token KL 无法由这些局部矩阵直接得到。

## dW 的有符号误差

固定一个方案以及 layer、rank、component、global expert、microbatch 和参数分片坐标。每个采样步先计算一张完整的差值矩阵。沿采样步逐元素累加，保留与该位置 dW 完全相同的行、列。设 R 是 BF16 参考，Q 是方案输出；每个前缀的累计张量为 Dₖ[i,j] = Σₜ≤ₖ(Qₜ[i,j] − Rₜ[i,j])。前缀按实际采集步排序，完整三个前缀依次用 [1]、[1,15]、[1,15,30]。这不包含未采集的 27 步。主结果按 FP64 求差和逐坐标累加，然后在有效坐标上求均值、min、max、RMS、总体 std。累计和保留原量纲，不除以 3。零值、峰度、分位数和有符号分布等末次统计和图表也来自这个张量。在线计算后释放整张数组。

| 文件 | 用途 |
|---|---|
| report/e_delta.csv | 各方案与各位置的累计统计。筛选 role=dW、boundary=raw_gemm 可查看 dW。三步齐全的末次记录取 step=30、temporal_samples=3、missing_steps 为空列表 |
| report/metrics.csv、report/records.jsonl | 全部原值、配对、累计指标。单步有符号均值在 kind=pair 的 signed_mean；累计结果在 kind=temporal 的 temporal_sum_mean/min/max/rms/std |
| report/index.html | 选择多个方案、组件、层、rank、专家、角色或步叠图，查看直方图、尾部、格式相关的指数与有效数分布、ULP、符号类别、分段误差、KL、偏移曲线等。拷贝整个 report/ 以保留 charts/ 和 index_parts/ |
| report/coverage.csv、report/issues.csv | 分组元素和记录覆盖，以及缺失、形状/坐标无法对齐和计算问题 |
| summary.json、checkpoints/ | 实时进度与每个位置的小型统计检查点。相同输入、范围和版本可续跑 |

`temporal_sum_mean` 为用户定义的 E[Δ]。`temporal_sum_rms` 为 sqrt(mean(Dₖ²))。`temporal_sum_std` 为 sqrt(mean((Dₖ−mean(Dₖ))²))。单步的 SFT 配对误差沿用 FP32 作差；累计时先将两个输出提升为 FP64 再作差和累加。累计指标按覆盖前缀统计，`temporal_valid_count` 给出该前缀仍有效的坐标数。

W、dW 轨迹以固定参数/分片坐标为基准。A、dY、Y、dX 默认按 `--temporal-positions verified` 核实有序样本与专家路由。更换 token 或无法核实身份时保留单步分布与单步误差，累计行标明实际匹配的步及缺步。`--temporal-positions slots` 可显式按相同形状和数组下标跟踪，跨步可能落在不同样本上。

任务运行过程中也可查看已经完成的位置。下面只看包含全部请求步的 dW 累计结果。

```bash
python3 show_dw_delta.py --step 30 --complete-only --layer 0 --rank 2 --component attn.wq_a
```

## 指标与资源

操作数按所处 GEMM 的方向提供原值和重构分布。主分量为 main，3MM 的残差为 residual，主分量加残差的数值分布为 effective。输出里 `raw_gemm` 是 FP32 累加结束的值，`applied_bf16` 是其 BF16 舍入值。原值直方图、|max|、|x| 的 P99.9、|max|/P99.9、零值率、峰度、块内峰值集中度等基于相应张量的值。对重构值的指数、有效数与块结构统计描述重构的数；本包不输出实机封装的低比特码流。五类符号变化、BF16 ULP、相对与绝对误差、方差留存率、直方图 KL 在同一输入/位置对齐后计算。全部有限元素的普通统计与 BF16 可表示值的位型计数使用全量；普通连续浮点的部分分位数和排名分段使用每条记录最多 131072 个样本。各类直方图可按角色、方向、边界分开，避免物理上共享的操作数被重复解释为不同训练样本。

`--workers` 是并行处理局部位置的进程数，`--blas-threads` 是每进程计算线程数。56 个可用 CPU 可从 7×8 开始，实际并发还受 tmpfs 余量和本批位置数约束。每批读取选定层的 BF16 成员，输入只暂存在 tmpfs。一批内共用所有方案、所有采样步的输入。默认批量按可用资源选择，`--layers-per-batch 1` 减少暂存但需要多次顺序读分卷。旧 BF16-only 原值任务的统计检查点不包含共同输入下四种方案的误差。

默认不长期保存量化张量、重构矩阵、GEMM 输出或完整 FP64 累计矩阵。持久空间由图表、逐位置 CSV 和续跑检查点决定。中断后用同一命令续跑；已提交的完整层/rank/组件跳过，未完成的位置重算。查看启动参数用 `python3 run_pseudoquant.py --help`，验证合成数据的端到端数值用 `python3 -m unittest discover -s tests -v`。
