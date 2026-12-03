# DeepSeek V4.1 BF16 / MXFP8 操作数数值分析

对整个 30-step 采集同时分析原值、逐步和累计误差、全部局部 dW 时，请从 [全量运行说明](FULL_RUN.md) 开始。直接执行 `python3 -u run_full_analysis.py --layers-per-batch 2` 即可按批暂存和回放。

这套工具在 Ubuntu 的 CPU 上读取 `DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30`，生成中文离线 HTML 图册和 CSV。可以分别观察两个运行的原始分布，再对同一位置可对齐的操作数计算 SFT 风格的误差。真实数值取自服务器的核心 `.pt` 分卷。

## 在现有服务器上运行

本次 retry 探针已经成功读取两个运行，正式分析直接使用 `analyze.py`。将工具 ZIP 放入 `/data/deepseek/`，在已安装项目依赖的环境中执行。

```bash
cd /data/deepseek
unzip -q DeepSeek_Dump_Numeric_v2.zip
cd DeepSeek_Dump_Numeric_v2
bash run_capture.sh smoke
```

这个小范围任务在两条运行中读取同一位置，筛选为 `--steps 1 --ranks 2 --layers 0 --components attn.wq_a`。生成的图册位于 `/data/deepseek/deepseek_numeric_v2_results/smoke/report/index.html`。同目录树中的 `smoke/review.zip` 包含结果摘要、覆盖量、配对、数值指标和读取问题，便于直接复核。

接下来可在同一终端按需运行下列任务。每项使用独立输出目录。

```bash
bash run_capture.sh full       # 两种运行的全部原值和可配对的单步误差
bash run_capture.sh temporal   # 一个前向 W 的跨步有符号误差张量
bash run_capture.sh dw         # 两条训练轨迹的局部重算 dW 及跨步误差张量
bash run_capture.sh simulate   # 对 smoke 中 BF16 / MXFP8 的前向 A 分别自动拟合并生成数据
```

`full/report/` 是全量图册，`full/review.zip` 是全量复核表。`temporal/` 和 `dw/` 各自保留相应张量和统计，`simulation/` 保存由 smoke 报告生成的仿真数组。若服务器路径不同，可用环境变量 `DATA_ROOT`、`RESULT_ROOT`、`PYTHON` 覆盖启动脚本的默认值。

后文的自选命令在工具目录执行。以下变量使用本服务器的路径，`OUT` 指向已生成的 smoke 报告。

```bash
REPO=/data/deepseek
ROOT="$REPO/DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30"
OUT="$REPO/deepseek_numeric_v2_results/smoke"
```

已确认的发布包可按采集契约和实际样本路径确定目标成员，并在读流时核对。命令会在各分支读完其目标成员时结束。首次小范围运行直接进行分析。需要实际枚举成员或读取归档内额外训练日志时，可使用以下命令。

```bash
# 建立实际成员清单
python3 analyze.py inventory --root "$ROOT" --out "${OUT%/*}/inventory"

# 使用完整清单分析（会扫描两个压缩流）
python3 analyze.py analyze --root "$ROOT" --out "${OUT%/*}/inventory" --scan-inventory
```

输入可以是已确认的 103 个 BF16 分卷和 77 个 MXFP8 分卷组成的目录。工作区仍是 Git LFS 指针时，程序按 OID 从本地对象缓存读取，支持部分已签出、部分在缓存中的情况。读取 TAR+zstd 可使用系统 `libzstd`。工作目录在 `$OUT/work`，也可通过 `--work-dir` 指定数据盘上的其他目录。数据、结果和工作目录之间应保留独立路径。

相同 OUT 中已有的兼容统计可复用。把所需任务的**整个 `report/`** 复制到电脑，用浏览器打开 `index.html`。复核统计时，可优先分享 `summary.json`、`coverage.csv`、`metrics.csv`、`pairing.csv` 和 `issues.csv`。要保留交互图形，请同时保留 HTML 旁的 `charts/`。

## 先读懂本次 dump

两个运行分别训练了 30 步。每个运行在 step 1、15、30 保存了 8 个 rank、10 层、4 个组件、microbatch 0 的操作数，每个运行有 960 个模块组、2,880 个核心 `.pt`。每个核心文件中 `records` 的长度取决于实际消费布局，报表记录数还受专家拆分影响。

| 核心文件 | 分析角色 | 在计算中的含义 |
|---|---|---|
| `activation.pt` | `A` | 模块输入激活，可能另存一份 Wgrad 消费布局 |
| `weights.pt` | `W` | 模块权重，可能另存一份 Dgrad 消费布局 |
| `activation_grad.pt` | `dY` | 从上游传入该模块的输出梯度，参与 Dgrad/Wgrad 计算 |

例如 `attn.wq_a` 输入宽 5120、输出宽 1280。BF16 样本中 `activation.pt` 为 `[359,5120]`，`activation_grad.pt` 为 `[359,1280]`。断定梯度角色时需看它对应正向计算的哪一端。旧实验里习惯写的“激活梯度 dA”，在这批具体文件里筛选 **dY**。同理，`phase=backward, consumer_role=wgrad, role=A` 表示 Wgrad 运算读取的输入激活。可用这份记录比较两次运行在 Wgrad 输入处的差异。实际计算出的 dW、dX 或 next-token logits 需要相应输出记录，这次抽查的核心文件只显示 W、A、dY。

探针包中 BF16 和 MXFP8 的两个读取器分别通过发布方 SHA-256 校验。每个运行抽取了 12 个文件，涵盖四个组件和三种文件。BF16 样本来自 step 1、rank 2、layer 0，MXFP8 样本来自 step 1、rank 6、layer 0。两者不能组成同 rank 的配对。上述小范围命令将从**服务器两个归档**读取共同的 rank 2。结构包提供字段、shape、dtype 和布局描述，std、分位数、KL 等数值均在读取真实分卷后计算。具体样本布局见 `SCHEMA2.md`。

## 按问题查看图册


| 问题 | 筛选方式和图形 |
|---|---|
| 全部层的 A 在 BF16 和 MXFP8 下，哪条轨迹长尾更重？ | 进入「原始数据」，选择角色 A、阶段 forward，再选中筛选结果。查看有符号直方图、绝对值尾部概率、绝对峰值/P99.9、尾部能量和峰度 |
| 想在一张图中比较 layer 0、3、9，或 gate_up 和 down | 在同一维度勾选多个值，再勾选想比较的记录。选择「分布与误差」叠加曲线，或选择「指标对比」，将 layer/step 作为横轴。可导出图中数据、SVG 和 PNG |
| 所有样本汇总后两种运行各是什么分布？ | 对有符号值、二进制指数或有效数直方图选择「按运行合并分布」。各箱按真实元素数合并。先固定角色和消费方向，避免同一操作数被前后向的不同布局重复计入 |
| MXFP8 是否产生大量极值码字，专家小组用了哪些 scale？ | 固定 MXFP8 运行、组件、专家、方向和角色，分别看元素码字、E8M0 scale 码字及 scale 指数。最高有限码字出现次数衡量端点占用，确认是否截断还需对照量化前值 |
| 想定位逐坐标的偏移 | 进入「配对误差」，核对相同 step/rank/layer、组件、专家、角色和布局，再查看 E[Δ]、ULP、相对 L2、五类符号和分段误差。空白或跳过原因见 `pairing.csv` |
| 想把 loss 的变化和操作数关联 | 查看「训练与评测记录」中的逐步相对 loss 偏差。当前 `accuracy_result.json` 记录的是 30 步 loss 偏差，门槛 0.5% 适用于 30 步的平均绝对相对偏差。step 1/15/30 有操作数快照 |

同一维度多选取并集，跨维度取交集。勾选大量记录时，「选中筛选结果」会对支持合并的原值直方图按运行汇总。其他图每页最多 64 条记录或曲线。图中 CSV、SVG、PNG 导出当前页，右上的筛选结果 CSV 包含全部命中记录。CLI 支持 `--steps`、`--ranks`、`--layers`、`--components`、`--roles`、`--experts`、`--microbatches`、`--runs`、`--phases` 和 `--consumer-roles`。组件和路径通配符请用引号包住。

```bash
# 只计算三个采样点的原值，查看两个注意力组件的前向输入激活。
python3 analyze.py analyze --root "$ROOT" --out "${OUT}_A" --raw-only \
  --steps 1,15,30 --ranks 2 --layers 0,3,9 \
  --components 'attn.wq_a,attn.wq_b' --roles A --phases forward

# 按实际消费方向比较两个专家组件的传入梯度分布。
python3 analyze.py analyze --root "$ROOT" --out "${OUT}_expert_dY" --raw-only \
  --steps 1 --ranks 2 --layers 0 --components 'ffn.experts.*' \
  --roles dY --phases backward --consumer-roles dgrad,wgrad
```

注意力 dY 的 BF16 共享记录名为 `dgrad_and_wgrad`。若要在命令行筛选出它与 MXFP8 Dgrad 的候选，请使用 `--roles dY --consumer-roles dgrad,dgrad_and_wgrad`，或保留完整消费方向后在网页里筛选配对记录。

## 怎么读配对结果

参考侧为 BF16，候选侧为 MXFP8，有符号误差为 `MXFP8 − BF16`。两次训练各自演进。即使初始样本指纹和学习率匹配，同一步同位置的差异仍会累积先前参数更新、激活传播、舍入以及 MoE 路由的影响。若要归因到某个算子在共同输入下的单步误差，需要固定同一组输入和权重，再进行两种格式的回放。

工具以文件内部身份与操作数布局建立候选。单侧独有布局、shape 差异、重复候选、显式样本或路由冲突均保留原值结果并记录配对状态。参数按全局专家和参数坐标比较。专家激活还要考虑 token 对应关系及组内顺序，当本地专家接收的行发生变化时，原值叠图仍可比较两边的分布。普通激活出现“仅张量坐标一致”时，判断逐元素误差前需补核样本身份和 token 顺序。`--require-ids` 可对缺少样本依据的激活采取更严格的筛选。`--aligned-rows` 是操作者基于外部证据的对齐声明，请仅在已核实相关坐标时使用。

详细定义、分母、零值处理和抽样范围见 `METRICS.md`。next-token KL 需要真实的 logits 快照，本批核心文件中没有发现这类快照。

## 按坐标累计多个采样步的有符号误差

下面将 layer 0、rank 2 的前向权重固定在同一组件和布局，对三个快照分别计算与权重同形的误差张量，再沿步数累加。打开「时间累计」可查看每个前缀累计张量的均值、最小值、最大值、RMS、总体标准差。

```bash
python3 analyze.py analyze --root "$ROOT" --out "${OUT}_W_time" \
  --steps 1,15,30 --expected-steps 1,15,30 --ranks 2 --layers 0 \
  --components attn.wq_a --roles W --phases forward --temporal
```

对于每个固定位置序列，`temporal_tensors/<series_id>/signed_sum.npy` 默认保存 Σₜ(MXₜ−BFₜ)，以 FP64 保留原始形状。增加 `--save-temporal-mean` 可将这个张量除以实际累计步数，另存为 `signed_mean.npy`。两种口径的前缀统计均写入报告。参考各前缀的有效坐标数、已观测步和缺失步。完整的三个快照对应三次求和，中间未捕获的训练步不会插值。缺失步、额外步和累计配对跳过原因可查 `report/records.jsonl`、`report/pairing.csv`、`report/issues.csv`。本例的 5120 × 1280 前向 W 含 6,553,600 个参数坐标，最后一个 FP64 和张量的数据区占 50 MiB。扩大到多层或多个专家时，磁盘用量会随保存的坐标总数增加。

同一命令的 `--roles` 也可选择 `A,dY` 等角色。权重和权重梯度可按参数坐标跨步追踪。动态激活或传入梯度默认需要在步内和跨步都有相同有序样本/token 的依据，专家还要核对路由和专家内排列。不同批次通常没有这种同一性。如果目标是统计每个数组下标的误差累积，可以显式选择 `--temporal-positions slots`，并将结果解释为“相同槽位”的累积。该选项保留步内 shape、已知样本及路由冲突检查。

## 用实际操作数重算一个算子的 Y、dX、dW

想查看局部输出的数值时，可选一个模块，分别用两个运行各自保存的输入在 CPU 上做 FP32 矩阵乘。下面检查 step 1、rank 2、第 0 层的 `attn.wq_a`。

```bash
python3 replay_gemm.py --root "$ROOT" --out "$OUT/replay_wq_a" \
  --step 1 --rank 2 --layer 0 --component attn.wq_a
```

默认取每个方向输出左上角最多 64 × 64 个坐标，每个坐标都完成整个归约维的求和。用 `--rows`、`--cols` 调整大小，`--full` 计算完整局部输出。专家组件还需传 `--expert` 和实际全局专家号。每个运行使用自己的权重、激活和传入梯度。稠密 BF16 分支按需要转置原生前向 W/A，输出中标为 `native_forward_reuse`。在 `$OUT/replay_wq_a/index.html` 查看绘图，在同目录的 `replay.json` 和 `metrics.csv` 核对各方向的覆盖和配对。重算结果默认要求样本及行对齐证据才计算跨运行误差，显式冲突会保留在配对原因中。局部 dW 只覆盖本 rank、本 microbatch，尚未累加其他 microbatch 或 rank，也未经过优化器更新。

### 累计重算的局部 dW

```bash
python3 replay_gemm.py --root "$ROOT" --out "${OUT}_dW_time" \
  --steps 1,15,30 --temporal --rank 2 --layer 0 --component attn.wq_a \
  --dw-comparison training-trajectories
```

`training-trajectories` 比较两条训练轨迹在同一参数坐标上的局部 dW，两边可有不同的 token、路由和归约长度。每个步都用两侧各自的 A、dY 重算，在 `replay.json` 核对其来源和覆盖。若要比较相同样本行的 dW，使用默认的 `--dw-comparison matched-rows`。Y、dX 的跨运行逐元素比较始终要求行对齐。

最终张量保存为 `dW_signed_sum.npy`，增加 `--save-temporal-mean` 可另存 `dW_signed_mean.npy`。默认仍使用相同的至多 64 × 64 个输出坐标。添加 `--full` 可追踪整个本地权重分片。两种累计口径的前缀统计都会进入报告。

## 按实际观测分布生成仿真张量

已有 smoke 报告时，可用 `bash run_capture.sh simulate --method empirical,normal,student_t` 分别试三种拟合。拟合使用完整报告的 `records.jsonl` 和 `charts/`。传入包含两者的 `report/` 目录，精简的 `review.zip` 只含复核表。下面为同一层、同一组件的两种前向激活各生成一个 128 × 5120 的张量。

```bash
python3 simulate.py --report "$OUT/report" --out "${OUT}_sim_A" \
  --steps 1 --ranks 2 --layers 0 --components attn.wq_a --roles A \
  --phases forward --consumer-roles forward --runs bf16,mxfp8 \
  --method auto --shape 128,5120 --dtype bfloat16 --seed 42
```

`--method` 可以选 `empirical`（经验分布）、`normal`（正态）、`laplace`（拉普拉斯）、`student_t`（Student t）或 `auto`。例如改用 `--method empirical,normal,student_t`，即可在相同筛选下输出三种方法各自的结果。也可按全局专家、microbatch、记录 ID 筛选，或用 `--count` 代替 `--shape` 指定元素总数。若希望恢复观测形状，可用 `--shape source`。输出中的 `fit_report.html` 叠加观测与生成的累积分布，`fit_summary.csv` 汇总拟合指标，`manifest.json` 记录来源和生成参数。

若要模拟刚得到的**最终累计误差张量**，可以直接使用 W 累计报告所在的 `temporal/report/`，或重算 dW 的 `dw/`。下面指定经验方法与自动方法，对同一份 dW 最终累计误差拟合。

```bash
python3 simulate.py --report "$REPO/deepseek_numeric_v2_results/dw" \
  --out "$REPO/deepseek_numeric_v2_results/simulation_dW" \
  --kind temporal --temporal-value sum --runs paired --steps 30 \
  --ranks 2 --layers 0 --components attn.wq_a --roles dW \
  --method empirical,auto --shape 64,64 --dtype float32 --seed 42
```

`--temporal-value mean` 可改为拟合 Dₖ/k。`--steps` 在时间累计模式下指序列**最后一个实际累加的采样步**。每个位置序列贡献一个最终张量。默认需保留 `signed_sum.npy` 或 `dW_signed_sum.npy` 及其对应报告，以便读取真实坐标值。若末次成功配对步早于 30，可据报告调整筛选。

BF16 输出 `*.bf16.npy` 以 uint16 保存原始 BF16 位型，读回可用 `torch.from_numpy(np.load(path)).view(torch.bfloat16)`。`--dtype float32` 生成常规 FP32 的 NPY 文件。生成器按单条观测的边际分布拟合非零有限值，按计数分配零值及非有限值，再打乱位置。原数据的 token 顺序、通道或块内相关性、BF16/MXFP8 逐元素误差关系需要另行建模。

## 核对解码数值

在服务器上可用 `bash run_capture.sh verify` 对若干**实际**消费记录执行独立参考校验。也可直接指定输出的 JSON 路径。

```bash
python3 verify_schema2.py --root "$ROOT" \
  --work-dir "$OUT/work" --out "$OUT/schema2_decode_check.json"
```

参考解码函数取自归档中已校验的读取器。探针未附带其依赖的 `operand_dump.restore`，工具依据原始字节、dtype 与 shape 实现了这个恢复接口。校验在同一份记录上比较两种解码结果，MXFP8 参考值按本实验口径舍入 BF16。

默认在每个运行各选一个 rank，检查注意力权重、传入梯度及专家 down_proj 的激活。可用 `--rank 2` 指定 rank。每条记录默认最多 2,400 万个元素，可用 `--max-elements` 调整。结果中的 `pass` 表示两类运行及分组 MX 目标均完成相应对照，`partial` 表示检查范围不足（如超过元素上限），`fail` 表示数值或读取检查失败。覆盖范围、差异数与原因在 JSON 中。

## 输出、磁盘与重跑

| 路径 | 内容 |
|---|---|
| `report/index.html`、`report/charts/` | 离线中文图册和按需加载的图形数据 |
| `report/coverage.csv` | 按运行与捕获维度统计观测张量、元素数，适合确认哪些角色、组件和布局实际出现在报告中 |
| `report/metrics.csv`、`report/records.jsonl` | 全部选中记录的数值和定位信息。表格可按层、组件、专家等二次整理 |
| `report/pairing.csv` | 候选身份、BF16/MXFP8 源路径、是否配对及理由 |
| `report/issues.csv`、`report/summary.json` | 读取/解码问题、当前选择、原值/配对等各类记录数 |
| `inventory.json`、`members.csv` | 文件清单和归档索引。执行全归档成员扫描时生成，记录归档中实际发现的成员 |

处理分卷时，程序顺序越过压缩流中位于目标前方的字节。首次访问可能需要等待，即使只选一层。对于顺序相差较大的 BF16/MXFP8 成员，程序暂存等待配对的数值，默认预算 12 GiB。超出预算时，可按批次回读已确定的配对。临时的单个 TAR 成员、解码工作数组和最终报告另计。调整待配对预算可用 `--cache-gib`。跨步累计另有 `--temporal-cache-gib` 的输入暂存预算，容量不足时会回读配对来源，缩小筛选范围可减少回读。处理超大运行也可将 `--work-dir` 放在另一块有空间的磁盘上。`--chunk-size` 和 `--sample-size` 分别控制统计分块元素数和部分分位数的抽样上限。

以下命令列出全部运行参数。

```bash
python3 analyze.py analyze --help
```
