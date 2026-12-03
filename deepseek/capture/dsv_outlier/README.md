# A、dA 数值分布与 outlier 分析

用于 `DSV41_flash_a5_mxfp8_step1_step2`。一次读取本地 dump 后，可以在浏览器里任意组合角色、step、rank、层和张量，查看合并分布，按选中的分布生成指定形状的测试张量。所有计算在本机 CPU 上完成。

## 1. 运行分析并打开报告

把工具包解压到 `D:\data`，让 `dsv_outlier` 与数据目录并列。已有 NumPy 和 PyTorch 的 Python 环境可直接运行以下 Windows CMD 命令。

```bat
cd /d D:\data
python dsv_outlier\analyze.py --root DSV41_flash_a5_mxfp8_step1_step2 --out dsv_outlier_results
start "" dsv_outlier_results\report.html
```

可先用实际存在的 step 1、rank 0、layer 0 做小范围检查。完成后执行上面的全量命令，同一输出目录会复用已有的成功结果。

```bat
python dsv_outlier\analyze.py --root DSV41_flash_a5_mxfp8_step1_step2 --steps 1 --ranks 0 --layers 0 --out dsv_outlier_results
```

本批数据标注为 **step 1、2**，共 8 个 rank、10 层、2 种角色，全量预期完成 320 个 PT 成员。输出 `Completed members 320/320` 和 `issues 0` 表示覆盖完整。step 按 ZIP 或回执中的真实编号识别，只有实际提供了 step 0 才可选择 0。一个 PT 可能包含多个张量。每次临时解出一个 A 或 dA 成员，分析完成后释放。

如需新建环境，可使用 64 位 Python 3.10–3.12，先在 CMD 执行以下命令，再运行分析。

```bat
python -m venv .venv-outlier
call .venv-outlier\Scripts\activate.bat
python -m pip install numpy
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

## 2. 在网页中选取要研究的分布

- **看全部 A 与全部 dA。** 在「合并分布」分别点「全部 A」「全部 dA」，对比零值率、RMS、绝对值 P99.9 和 Top 0.1% 平方能量占比。极值把主体压在中心时，将直方图切换到「中心区间（±3 RMS）」。左右两侧落在视窗外的元素数会单独显示。
- **看某个 step 或一组层。** 例如保留 dA、step 1、rank 0 和 3、层 0 和 9。每个菜单内可多选，菜单之间取交集。继续选择张量键或个别张量，就能比较某个模块或特定成员。图上显示所选张量数和有限元素数，直方图可下载为 SVG。
- **并列比较层或 step。** 在当前筛选下展开「分组比较」，例如勾选「角色」「Step」「层」。每一行汇总一种组合，并按各组自己的 RMS 计算尾部。点击「导出分组 CSV」可下载全部对照行。
- **定位极端值。** 切到「逐张量」，按 Top 0.1% 能量或 6×RMS 尾部能量降序，点开张量查看带符号峰值、通道和原始坐标。稀疏 dA 可以同时查看零值率和仅非零值的 RMS。查看 step 间热点是否重现，可用 `step_channels.csv` 的同 rank 配对和 Jaccard。

**合并统计与各层排名回答不同的问题。**

| 想了解什么 | 计算方式 | 去哪里看 |
|---|---|---|
| 从这一组选一个保存值，通常多大，极端值占多少 | 合并有符号频数，每个观测元素等权。按组内 RMS 重新计算阈值、点占比和能量占比 | 网页「合并分布」、`group_summary.csv` |
| 哪一层在多个 rank 上都有重尾 | 每个张量按自身 RMS 算指标，先在同一 rank 内取中位数，再对有效 rank 取中位数 | `findings.md`、`by_layer.csv` |
| 极端值持续出现在某个通道、位置或 32 元素块吗 | 在单张量坐标中计数，检查命中最多的通道、行、位置和块内峰值能量 | 网页「逐张量」、`top_channels.csv`、`top_positions.csv`、`tensor_summary.csv` |

所有比例在 CSV 中取 0–1，网页显示百分数。超阈值指绝对值**严格大于**指定 RMS 倍数，能量指有限值的平方和。跨 rank 多次保存同一数据时，每份观测分别计数。比较整体分布时可以分别选择 A、dA，避免二者的幅值尺度互相影响。

## 3. 按选中分布生成张量

**命令行直接选择。** 以下命令用全部 A（所有可用 step、rank 和层）生成一个形状为 `[1,293,4,5120]` 的 BF16 张量。使用 `--roles dA --steps 1 --ranks 0,3 --layers 0,9` 即可改成上面的梯度示例。

```bat
python dsv_outlier\simulate_distribution.py --input dsv_outlier_results\review.zip --roles A --shape 1,293,4,5120 --dtype bf16 --seed 42 --out synthetic_A.pt
```

**复用网页上的当前选择。** 在「合并分布」点击「导出采样分布 JSON」。将下载的 `distribution_角色_n张量数.json` 重命名为 `selected_distribution.json`，放到 `D:\data` 后运行。JSON 已包含筛选结果。

```bat
python dsv_outlier\simulate_distribution.py --input selected_distribution.json --shape 256,5120 --out synthetic_selected.pt
```

- `--input` 也支持分析输出目录或 `distribution_profiles.json`。这两种输入以及 `review.zip` 可用 `--key` 精确指定内部键，也可用 `--key-regex` 匹配多个键。
- 默认 `--method stratified` 让每个数值的次数尽量接近其目标频率，再打乱位置。目标元素数与参考一致时，转换输出 dtype 前可保留参考频数。换成较小的 shape 后，原来只出现一两次的极值可能消失。`--method iid` 提供独立随机抽样，固定 `--seed` 可复现。
- 默认 `--nonfinite preserve` 将观测到的 NaN、+Inf、−Inf 纳入采样，可改为 `exclude`。可选 `--dtype bf16|fp16|fp32|fp64`。`.pt` 保留所选 dtype，BF16 写入 `.npy` 时以 FP32 无损承载其数值。
- 同目录的 `synthetic_A.fit.json` 对照参考分布与输出张量在目标 dtype 下的实测统计，包括零值率、P99.9、超过参考 6×RMS 的点和能量占比。合成张量用于模拟**单元素边缘分布**。元素位置经过随机打乱，不能据此检验原始通道/位置热点、相邻值的块相关性或 A 与 dA 的配对关系。

## 数据、精度与复核

`activation.pt` 对应 A，`activation_grad.pt` 对应 dA。你提供的 step 1、rank 0、layer 0 元数据显示二者均为 BF16，shape 均为 `[1,293,4,5120]`。训练配方中的 MXFP8/E4M3 与 PT 中实际保存的 dtype 分别记录。已存 BF16 直接统计。确认包含 MXFP8 元素和块 scale 时，先按 32 元素分组解码并将乘积舍入 BF16，再统计。其他实值浮点张量保留保存精度。每个张量的转换路径、原 dtype、scale 键与量化轴见 `tensor_summary.csv`。

BF16 和 FP16 的频数按每个实际取值精确计数。其他浮点张量若有超过 4,096 个不同的有限值，则使用有符号分箱并保留极值。此时合并分布中的分位数、直方图、尾部比例及模拟数据按代表值近似，结果标记为 `approx`。均值、标准差、RMS 和极值仍来自全量统计。合并前的逐张量绝对值分位数与尾部指标始终基于该张量的全部有限元素。

| 文件 | 用途 |
|---|---|
| `group_summary.csv` | 含全体、角色、角色×step、角色×rank、角色×层、角色×step×层的合并指标。按 `grouping` 区分各类结果。 |
| `distribution_profiles.json` | 每个张量的有符号取值及频数、非有限计数、选择标识。供自定义组合与模拟采样。 |
| `histogram_bins.csv` | 单张量有符号直方图，含完整范围、中心范围、各箱边界和计数。 |
| `top_values.csv`、`top_rows.csv`、`top_positions.csv` | 极值原始坐标与热点。默认末轴为通道，在上述四维样本中，位置下的四个槽位可分行检查，也可按位置汇总。 |
| `member_inventory.json`、`tensor_inventory.csv`、`issues.csv` | 每个成员的来源、shape、dtype、跳过与错误原因。 |
| `review.zip` | 打包各表、频数与清单。可直接用于复核或生成测试张量。 |

如需检查某个成员树或为非标准 MXFP8 打包显式指定解码方式，可先运行下面的命令，再依据写入端确认的键和编码配置 `--schema`。

```bat
python dsv_outlier\inspect_dump.py --root DSV41_flash_a5_mxfp8_step1_step2 --step 1 --rank 0 --layer 0 --out inspect.json
```

例如，已确认 A 的 FP8 元素保存在 `q`、E8M0 块尺度保存在 `scale`，采用昇腾成对布局、末轴分组时，可使用以下 JSON 文件作为 schema。

```json
{"rules":[{"role":"A","payload_key":"q","scale_key":"scale","element_format":"e4m3fn","scale_format":"e8m0","scale_layout":"cann-paired","quant_axis":-1}]}
```

E8M0 字节 0–254 映射为 `2**(code-127)`，255 表示整块 NaN。普通浮点乘法尺度使用 `numeric`，无偏的有符号整数指数使用 `exponent`。`quant_axis` 用于块 scale 解码，`--channel-axis` 用于热点分析和 32 元素分块诊断。峰值占块平方和至少 50% 或 90% 的比例衡量该观察轴上的块内能量集中度，量化误差需要用对应的量化前后结果另行测量。[OCP MX 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [昇腾 AntiMxQuant 文档](https://gitcode.com/cann/ops-nn/blob/c38129ea1e58d3c1a035f83f14a8589f288e529e/quant/anti_mx_quant/README.md)
