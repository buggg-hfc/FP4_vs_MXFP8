# DeepSeek BF16 回放、误差统计与报告

这里收录 BF16 捕获数据的伪量化回放与统计。输入采用原采集目录的 schema、分卷和校验信息。训练格式包括 MXFP8 train、HiF4 阈值版 3MM、NVINT4 动态 dY 尺度 3MM、NVFP4 动态 dY 尺度 3MM。生产 GPU 回放使用 FP32 模拟，保留各卡固定输入核验、真实 BF16 位置的 CPU/GPU 核验及成功位置的断点。

## BF16 写回后的统一指标与图表

`replay_applied.py` 从 BF16 采集分卷还原 A、W 和上游 dY，按原始消费布局重算前向 Y、输入梯度 dA（dX）和权重梯度 dW。每个位置的四个方案共用 BF16 参考。参考和候选的 FP32 GEMM 输出分别舍入为 BF16 后，才计算十一项误差指标、dW 幅值分段与 dW 时间和。每次本地 dW 按写回后有限参考值的绝对值稳定排序，分为 0–10%、10–30%、30–70%、70–100%。dW 时间和固定 rank、层、组件、专家、microbatch 和参数坐标，沿实际采集步累加，表内保留采样步前缀。

已有 V4 结果时，在完整仓库根目录设置 `RUN` 为原结果目录，然后执行：

```bash
RUN=/data/lz/jia_austin_data/deepseek_bf16_pseudoquant_gpu_fast_ulpfix
python3 -u deepseek/pseudoquant/replay_applied.py --run "$RUN" \
  --device cuda --gpus 0,1,2,3,4,5,6,7 --workers 8 --blas-threads 6
python3 -m unified_metrics --input "$RUN/applied_metrics" --out "$RUN/report/applied_bf16"
```

`--run` 从 configuration.json 读取 BF16 分卷位置、数值配方和原选择范围。旧的分段摘要缺少新百分段与 ULP 对数和所需的信息，因此这条命令重新读取 BF16 分卷，无需 MXFP8 分卷。直接从采集开始时，将 `--run "$RUN"` 换成 `--root "$CAPTURE" --out "$RESULT"`，再用 `--input "$RESULT"` 生成报告。可用 `--layers`、`--ranks`、`--components`、`--steps` 限定范围，改用不同范围时另选新输出目录。`--validate-only` 可单独运行 GPU 校验，正式 CUDA 作业在开始计算前也会校验固定输入的各卡数值、写回统计与一个真实采集裁剪样本。

每卡一个工作进程。默认按层批次读取 BF16 分卷，临时输入留在 `/dev/shm`，最终只保存汇总状态和覆盖信息。`watch -n 10 cat "$RUN/applied_metrics/summary.json"` 可查看已完成的位置数和分卷读取进度。中断后重复同一条回放命令，只补算未完成或校验失败的位置。`records/` 下的已提交位置可提前生成阶段性报告，最终用新的报告输出目录汇总全部位置。

### 核对原作业目录

ULP 修复交接脚本读取早期的 `deepseek_bf16_pseudoquant_gpu`，将 V4 结果写到 `deepseek_bf16_pseudoquant_gpu_fast_ulpfix`。V3 的默认目录为 `deepseek_bf16_pseudoquant_gpu_fast`。在服务器上可以直接读取配置，核对实际版本、采集路径和范围。下列检查只读 JSON：

```bash
python3 - <<'PYCONFIG'
from pathlib import Path
import json
base = Path("/data/lz/jia_austin_data")
for path in sorted(base.glob("deepseek_bf16_pseudoquant_gpu*/configuration.json")):
    cfg = json.loads(path.read_text())
    print(path.parent, cfg["code"], cfg["source"], cfg["options"]["steps"], sep="  ")
PYCONFIG
```

标准 V4 发布的 code 为 `3dca8e6e9bad3b1d30a6ba4de1a0f2363000e38ca8c6103ca7d56460babb684d`。`--run` 还核对采集契约、BF16 分卷签名和数值配方。分卷签名包含绝对路径、inode 和文件时间；搬盘后可能变化。独立回放时用 `--root` 指向含 `FINAL_REPORT.json` 的当前采集目录，以 `--out` 指定新的统计目录；如要重复旧范围，沿用旧配置的 `layers`、`ranks`、`components` 和 `options.steps`。随后用该统计目录作为统一报告的 `--input`。

## 从源码运行

在仓库根目录执行 `cd deepseek/pseudoquant`，然后设置自己的输入和输出路径。原始 BF16/MXFP8 分布统计、仿真与样本导出见[采集分析目录](../capture/)。

回放与采集统计共享的读取器、张量解码、时间累计和报表资源维护在 [capture/online/deepseek_numeric](../capture/online/deepseek_numeric/)。回放包内通过相对符号链接加载这些文件。进入完整仓库即可运行。若只把回放工具发给另一台机器，可从仓库根目录执行 `tar -chzf /tmp/deepseek-pseudoquant.tar.gz deepseek/pseudoquant`，在目标机器解压后进入 `deepseek/pseudoquant`。其中 `-h` 会把链接指向的源码写进压缩包。

回放依赖 Linux、Python 3.10+、NumPy、PyTorch 及 Zstandard 库。下表列出对输入和资源要求不同的入口。

| 工作 | 命令 |
|---|---|
| 查看回放参数 | `python3 kit/DeepSeek_BF16_PseudoQuant/run_pseudoquant.py --help` |
| 八卡回放前的 CPU/GPU 数值对照 | `python3 kit/DeepSeek_BF16_PseudoQuant/run_pseudoquant.py --root "$CAPTURE" --device cuda --stats-device cuda --gpus 0,1,2,3,4,5,6,7 --profile sft-v2 --carrier fp32 --validate-only --out "$CHECK"` |
| 全量 BF16 伪量化 | `python3 -u kit/DeepSeek_BF16_PseudoQuant/run_pseudoquant.py --root "$CAPTURE" --device cuda --stats-device cuda --gpus 0,1,2,3,4,5,6,7 --workers 8 --blas-threads 6 --profile sft-v2 --carrier fp32 --out "$RUN"` |
| 总体图表、分段、采集步与方案筛选 | `python3 kit/report --run "$RUN"` |
| 已有结果的全组件 Y、dW、dY 数据表 | `python3 export_grouped.py --run "$RUN"` |
| 按位置补算 117 个分段字段及 dY 并导出 | `bash complete.sh "$RUN"` |
| 只补算 dY 操作数分段 | `python3 dy_supplement.py --run "$RUN" --device cuda --gpus 0,1,2,3,4,5,6,7` |
| 构建可在同一 Python 环境中独立分发的报告程序 | `python3 kit/build_report.py` |

`CAPTURE` 为包含 BF16 分卷的原数据集根目录，`RUN` 为回放输出目录，`CHECK` 为独立校验目录。前向和 dW 各自区分 FP32 GEMM 输出与 BF16 舍入边界。dY 是已捕获的上游梯度，按其在 dX、dW 运算中的实际量化方向分别保留。dW 时间累计沿采集步对相同参数坐标的有符号误差逐元素相加，随后统计张量均值、极值、RMS 和标准差。

| 源码位置 | 内容 |
|---|---|
| `kit/DeepSeek_BF16_PseudoQuant/` | V4 生产回放、四种格式的 CPU/CUDA 实现、内存分块、原始分布和算子误差、dW 累计、验证程序、测试和第三方 NOTICE。生产 Python 源码指纹与 V4 发布包一致。 |
| `kit/run_full_bands.py`、`kit/pq_full_bands.py` | 用原输出对补算七个参考尺度区间与五个参考幅值排名区间的统计量，逐位置校验、写入统计检查点。 |
| `kit/report/` | V4 离线 HTML、CSV 和可选 PNG 的可编辑源码。 |
| `export_grouped.py`、`dy_export.py`、`dy_supplement.py` | 跨层、rank、组件与专家汇总 Y、dW、dY，导出指标、分段、累计、覆盖四张表。 |
| `history/` | 已取得的历史版本差异、重建程序、V3 交接脚本。 |

原发布说明分别在 [伪量化回放](kit/DeepSeek_BF16_PseudoQuant/README.md)、[完整小值分段](kit/README.md) 和 [Y/dW/dY 分组导出](GROUPED_USAGE.md)。其中压缩包解压命令适用于当时的独立分发方式。代码仓库中的操作从本目录直接开始。

## 历史源码

当前完整目录源自 `DeepSeek_grouped_Y_dW_dY.zip`，包含 `DeepSeek_Full_Small_Value_Metrics.zip` 及其依赖的 `DeepSeek_BF16_PseudoQuant_GPU_stats_v4.zip` 和 V4 报告。V4 数值代码指纹为 `3dca8e6e9bad3b1d30a6ba4de1a0f2363000e38ca8c6103ca7d56460babb684d`。发布版 V4 报告的 SHA-256 为 `104bfca30bdd78c9a738cef24d08fb6650859872515b573f94c675ba677a6334`。仓库中的脚本可直接加载解开的报告源码。

| 重建版本名 | 对应交付 | 适用范围 |
|---|---|---|
| `replay-nv-scale-fix` | `DeepSeek_BF16_PseudoQuant.zip` 的 NV 尺度修复快照，生产指纹以 `761e4edb` 开头 | V100 上的四方案量化及 CPU 统计，与 V4 迁移兼容的原回放 |
| `replay-gpu-stats-v3` | `DeepSeek_BF16_PseudoQuant_GPU_stats_v3.zip` | GPU 统计、断点与旧结果迁移的历史实现 |
| `report-v2` | `DeepSeek_Overall_Errors_v2.pyz` | 从既有报告重建各方向总体与分段 |
| `report-v3` | `DeepSeek_Overall_Errors_v3.pyz` | 增加跨 Y/dX/dW 的总体汇总 |

[版本清单](history/releases.json) 记录基线、版本关系、可执行文件及原交付的校验摘要。`history/changes/` 保存标准 RCS 行差异（`diff -n`）。下例只使用 Python 标准库，校验基线与中间版本，在新目录写出独立源码并恢复可执行权限。

```bash
python3 history/restore.py replay-nv-scale-fix /tmp/deepseek-nv-scale-fix
python3 history/restore.py report-v3 /tmp/deepseek-report-v3
python3 /tmp/deepseek-report-v3 --help
```

维护历史差异时，可用 `diff -n 基线文件 历史文件` 生成对应的 `.rcs` 文件。变更基线源码后，请在临时目录还原受影响版本，核对原发布的校验摘要。

原回放套件的测试可在 `kit/DeepSeek_BF16_PseudoQuant/` 下用 `python3 -m unittest discover -s tests` 执行；涉及 PyTorch、CUDA 或真实分卷的校验需相应环境和输入。
