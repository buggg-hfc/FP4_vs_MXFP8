# DeepSeek BF16 / MXFP8 dump 数值分析

面向 Ubuntu 上的 `DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30`。入口直接读取 `bf16.tar.zst.part0000…`、`mxfp8.tar.zst.part0000…`。已解压目录和普通 ZIP 也可读。计算使用 CPU；结果是可在浏览器离线查看的 HTML 图册、CSV 和诊断清单。

## 在 Ubuntu 上开始

在下载仓库中执行，记下首行输出的绝对路径。

```bash
DATASET=DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30
export ROOT="$(find "$PWD" /data -type d -name "$DATASET" -print -quit 2>/dev/null)"
test -d "$ROOT" && printf 'ROOT=%s\n' "$ROOT"
```

激活服务器已有 PyTorch 环境。推荐 Python 3.10+、PyTorch 2.5+ 和 NumPy 1.24+。Ubuntu 解码分卷使用系统 libzstd，也支持 Python 包 `zstandard`。读取 safetensors 时另外需要 `safetensors`。在放有本 ZIP 的目录解压并运行。

```bash
unzip -q DeepSeek_Dump_Numeric_v1.zip
cd DeepSeek_Dump_Numeric_v1
python -c 'import torch,numpy; print(torch.__version__, numpy.__version__)'
export OUT="$(dirname "$ROOT")/deepseek_numeric_results"

# 首次会清点全归档；在 step 1、rank 0、layer 0 上先核对实际成员及配对。
python analyze.py analyze --root "$ROOT" --out "$OUT" --steps 1 --ranks 0 --layers 0
cat "$OUT/report/summary.json"

# 全量分析，覆盖两个运行、所有实际捕获的张量。已算的原值和配对指标可复用。
python analyze.py analyze --root "$ROOT" --out "$OUT"
```

把 `$OUT/report` 整个目录复制到电脑，双击其中的 `index.html`。HTML 会按需加载同目录下的 `charts/`。实际运行记录在 `report/summary.json`，读取或解码问题在 `report/issues.csv`。同一个 OUT 展示最近一次命令选中的范围，保留历史筛选报告时使用不同的 OUT。先运行小范围再跑全量可复用同一 OUT 的清单和计算缓存。

### 快速提供资料以核对真实布局

仅需说明文件时，在上面设置好 ROOT 后执行：

```bash
(cd "$ROOT" && find . -maxdepth 1 -type f \( -iname 'README*' -o -iname 'FINAL_REPORT.json' -o -iname 'accuracy_result.json' -o -iname 'SHA256SUMS*' \) -print0 | tar --null -czf /tmp/deepseek_capture_info.tar.gz -T -)
tar -tzf /tmp/deepseek_capture_info.tar.gz
```

也可以从每个运行抽查几个真实文件，输出张量键、保存 dtype 和 shape：

```bash
python probe_capture.py --root "$ROOT" --work-dir "$OUT/work" --files-per-run 3 --out /tmp/deepseek_tensor_probe.json
```

如果只需全体成员路径、大小和元数据：

```bash
python analyze.py inventory --root "$ROOT" --out "$OUT"
head -n 25 "$OUT/members.csv"
```

## 按问题选择视图

| 想看的问题 | 操作 |
|---|---|
| 两种运行的激活是否出现长尾？ | 打开原始分布，固定 A、step、rank、layer、component、microbatch，勾选 BF16 和 MXFP8。比较有符号直方图、绝对值尾部、零值率、绝对值 P99.9 和峰度。直方图支持显示统计标线 |
| 哪些层、组件或专家更容易出现尖峰？ | 多选层、组件或专家。选指标对比，用 layer 或 step 作横轴，比较绝对峰值/P99.9、超阈值比例和尾部能量。可以导出图中数据或 SVG/PNG |
| A 和 dA 的指数范围相差多少？ | 固定组件后多选 A、dA，对比指数分布；需要观察不同 rank 时勾选多个 rank。零值在单独的零值指标中 |
| 同一参数或激活，两种运行偏到哪一边？ | 选择配对误差，查看 E[Δ]、绝对/相对误差、BF16 ULP、相对 L2、五类符号和按参考幅值分段的误差，再核对 pairing.csv 的配对依据 |
| 是否能看训练 loss 和 next-token KL？ | 对现有 JSON/JSONL 中明确记录的 loss、CE、PPL 或 accuracy，在运行指标中查看。next-token KL 另需同位置、同词表顺序的 logits 及相同输入证据 |
| 只看早期 dA 或一个注意力子模块？ | 网页多选 step 与角色，或命令行 `--roles dA --steps 1 --layers 0,1 --ranks 0,1`。组件名以 coverage.csv 为准，如 `--components 'attn.wq_a,attn.wq_b'` |

要查看所有层合起来的 A 分布，在原始数据页筛选角色 A，点击“选中筛选结果”，在有符号直方图、指数或有效数分布中切换“按运行合并分布”。每个箱按实际元素数相加，可直接比较 BF16 与 MXFP8 全体所选 A。其他图仍可逐张量叠加。

多选同一维度取并集，跨维度取交集。CLI 可组合 `--runs`、`--steps`、`--ranks`、`--layers`、`--roles`、`--components`、`--experts`、`--microbatches` 及 `--path-glob`。输入未知时先查看 `members.csv` 和探针结果。只读某一条运行或使用 `--raw-only` 可直接做原值统计。示例按捕获记录中的真实 step 数字筛选。

## 配对与解码

- 按档案路径、step、rank、layer、component、role、expert、microbatch、逻辑张量名/内部键建立候选，并检查 shape。重名、shape 不同、单侧缺失、已知样本/路由冲突均记录至 `pairing.csv`。有冲突的条目保留可用的原值记录。
- 普通激活缺少样本标识时，“仅张量坐标一致”会显示在配对依据中。使用 `--require-ids` 可只接受有样本/序列标识的激活。专家激活需要样本与路由对应，logits 需要相同输入 token；若从外部记录确认了样本、顺序、路由及词表约定，可显式使用 `--aligned-rows`。已有冲突仍会排除。参数快照与参数梯度按相同参数分片坐标比较，检查训练的并行划分是否一致。
- 已存实数按其 dtype 直接分析。若文件来自 MXFP8 运行而真实 dtype 是 BF16，输出表示方式为 `stored_bfloat16`。打包的 MXFP8 在知道元素编码、scale 编码、32 元素分组的轴及布局后解码，并舍入 BF16。普通浮点 scale 和编码字节有不同含义。无可信信息时在 `issues.csv` 记录原因。
- 同名参数、模块和序列必须具有相同物理语义。部分实现将多个专家沿同一张量轴堆叠，`expert` 筛选针对路径、键或 sidecar **明确标识的专家**。没有专家 ID 的堆叠张量保留为整体，不能据一段普通数组推断各行的专家归属。
- 只看到权重 W 或激活 A 时，仍可分别比较其分布和已对齐坐标。算子局部误差需要同输入回放，下一 token 指标需要 logits，dW 时间累计需要实际 dW。完整定义与 SFT v2 差异见 `METRICS.md`。

若两个运行的字段命名不同，或需要外部声明编码，可用 JSON 规则。以下是示例，使用前请按实际键、写入端定义和 probe 输出替换。路径是 `members.csv` 中的逻辑路径，`key` 是容器内部键，根对象为 `""`。

```json
{
  "rules": [
    {"path": "*bf16*/*input_tensor.npy", "key": "", "set": {"run": "bf16", "role": "A", "component": "attn.wq_a", "pair_id": "wq_a_input"}},
    {"path": "*mxfp8*/*packed_input.pt", "key": "operand", "set": {"run": "mxfp8", "role": "A", "component": "attn.wq_a", "pair_id": "wq_a_input"},
     "decode": {"data_key": "codes", "scale_key": "scales", "element_format": "e4m3fn", "scale_encoding": "e8m0", "axis": -1, "block_size": 32, "scale_layout": "compact"}}
  ]
}
```

把规则保存成 `layout.json`，分析命令增加 `--rules layout.json`。支持紧凑 scale 和显式昇腾成对布局 `cann-paired`；此例描述一个 PT 对象内的元素与 scale。分别存于多个独立文件、额外介入反向缩放、非标准 padding 或布局时，需要来自写入端的映射。可提交 probe JSON 进一步适配。

## 可选 dW 跨步累计

以下例子只跑同一 rank、同一层的 dW，以控制临时磁盘占用：

```bash
python analyze.py analyze --root "$ROOT" --out "${OUT}_dw" \
  --roles dW --ranks 0 --layers 0 --steps 1,15,30 \
  --temporal --expected-steps 1,15,30 --keep-latest
```

对同一参数坐标累计实际配对的 Δ，每个采样点输出均值、极值、RMS、std 和信号保留系数。结果列出已用和缺失的捕获步。`--keep-latest` 将最终误差场写到 `latest_dW/*.npy`；`records.jsonl` 中的 `latest_file` 可定位它。若完整数据只有 A/dA/W，则 dW 筛选结果为空。

## 文件及运行资源

| 文件 | 用途 |
|---|---|
| `inventory.json`、`members.csv` | 成员路径、大小、索引签名、小型 JSON 元数据和路径推断结果 |
| `report/coverage.csv` | 按运行、step、角色、组件、dtype、表示方式统计张量数和元素数，独立 rank 上的观测各计一次 |
| `report/metrics.csv`、`records.jsonl` | 逐条原值、配对、时间前缀和已有训练/评测指标，含来源 |
| `report/pairing.csv`、`issues.csv`、`summary.json` | 配对成功/跳过原因、读取问题和本次筛选计数 |
| `report/index.html` 及 `report/charts/` | 离线交互图表，支持多选比较与图中数据导出 |

首次 inventory 会顺序解压两个归档流以读取 TAR 头和元数据；它不会把两个完整运行展开到磁盘。随后再顺序扫描已选运行进行统计。已建索引会在输入路径、大小、mtime 相符时复用。重跑相同配置会复用已完成张量的统计和图表，压缩流仍需重新读过；输入变更或更新代码后可指定新的 OUT。需要验证发布方的字节校验时，在数据目录使用其 SHA256SUMS 对照运行 `sha256sum -c SHA256SUMS`。

默认待配对磁盘缓存预算为 12 GiB。两条轨迹的遍历次序差异较大时，工具会在收集到双方真实键后分批回读。单张量要能放入预算。可用 `--cache-gib 24` 调整。dW 时间累计另有 `--temporal-cache-gib`（默认 16 GiB）存放选中的配对输入，计算时每个坐标还需要两个 FP64 累加器，保存最终张量需要额外空间。临时 TAR 成员或内嵌 ZIP、输出和累加器另计。使用 `--work-dir /data/...` 指向有空间的位置，`--out` 及 `--work-dir` 均放在数据集目录之外，默认工作目录为 OUT/work。建议先固定 rank 和层核对输出。

## 合成验证


```bash
python examples/make_demo.py /tmp/ds_numeric_demo
python analyze.py analyze --root /tmp/ds_numeric_demo --out /tmp/ds_numeric_report --temporal --expected-steps 1,15
python -m unittest discover -s tests -v
```
