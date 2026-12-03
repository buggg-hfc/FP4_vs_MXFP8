# FP4 vs MXFP8

OLMoE 预训练、GSM8K SFT 微调和 DeepSeek 捕获张量的低精度数值实验代码。主要对照为 BF16、MXFP8、HiF4 3MM、NVINT4 3MM 和 NVFP4 3MM。各实验目录保留其采用的量化配方、参考边界与统计口径。

| 要做的实验 | 从这里开始 |
|---|---|
| OLMoE 从零预训练、断点续训，绘制 loss/PPL 或检查训练期间的误差与 dW 时间累计 | [OLMoE 预训练](olmoe/pretraining/README.md) |
| OLMoE-1B-7B-0924 的 H20 SFT、共同输入量化诊断、GSM8K 和 ARC-Challenge 下游正确率 | [OLMoE SFT](olmoe/sft/README.md) |
| 从 DeepSeek 分卷读取 BF16/MXFP8 原始数据，分析 A、dA 和其他张量的分布、离群值，抽取样本或生成仿真数据 | [DeepSeek 原始数据与分布统计](deepseek/capture/README.md) |
| 用同一组 DeepSeek BF16 输入回放四种格式，对比前后向算子误差、完整小值分段，导出跨组件 Y、dW、dY 数据 | [DeepSeek 伪量化回放与报告](deepseek/pseudoquant/README.md) |

## BF16 写回后指标与图册

新的跨格式算子报告统一比较双方舍入至 BF16 后的输出。两张表分别汇总总体、Y、dW、dA，以及 dW 的四个幅值段。ULP 几何均值仅统计非零 ULP 误差。图册含各组件的指标柱状图、dW 逐坐标误差时间和与可取得的模型曲线。已有 OLMoE 训练、DeepSeek 分卷的采集及出图命令见 [统一报告指南](unified_metrics/README.md)。

## 运行入口

在仓库根目录执行以下命令可以查看 B200 逐坐标累计训练与 DeepSeek 统计工具的参数。

```bash
bash olmoe/pretraining/olmoe_native_temporal/run_native.sh help
python3 deepseek/pseudoquant/kit/DeepSeek_BF16_PseudoQuant/run_pseudoquant.py --help
python3 deepseek/pseudoquant/export_grouped.py --help
```

已有 DeepSeek 回放结果时，设置 `RUN` 为包含 `configuration.json`、`checkpoints/` 和 `report/` 的目录，然后运行：

```bash
python3 deepseek/pseudoquant/export_grouped.py --run "$RUN"
```

结果写入 `$RUN/report/grouped_Y_dW_dY/`。`metrics.csv` 汇总所有组件，`bands.csv` 给出按参考尺度与幅值排名划分的误差，`dW_temporal.csv` 保留 dW 的逐坐标时间累计。dY 是反向传播的上游梯度，记录按计算 dX 和 dW 时的两种使用方式区分。

## 将一个实验单独带到服务器

在支持符号链接的完整 Git 工作树中，可以直接使用上面的原有入口。若只部署其中一个实验，或 Windows 检出时未启用符号链接，可在仓库根目录执行以下命令。导出器从当前提交读取源码，把所有共享文件展开为普通文件，并在支持 Unix 权限的文件系统上保留脚本的可执行位。目标目录需要尚不存在。

```bash
python3 tools/export_source.py deepseek/pseudoquant ../deepseek-pseudoquant-standalone
python3 tools/export_source.py olmoe/sft/metrics_v2 ../olmoe-sft-standalone
```

可以用 `--revision <提交或标签>` 指定版本。DeepSeek 历史发行包也可从导出的项目离线还原，版本名和命令见对应的采集与回放说明。

## 选择参考口径

- **训练与 SFT** 的学习曲线、验证 CE/PPL、固定输入的算子误差和下游正确率各有独立入口。同一格式在自身训练轨迹上的指标与 BF16 轨迹上的影子回放回答不同的问题。对比时应对齐 checkpoint、采样步、层、专家和参考精度。
- **时间累计 dW** 在同一参数位置沿已采样步逐元素相加，再对得到的误差张量计算均值、极值、RMS 和标准差。查看实际覆盖步请读取对应报告中的采样前缀。
- **DeepSeek 数据分析** 区分捕获文件实际保存的数值和以 BF16 捕获为共同输入的伪量化回放。V100 上的伪量化采用 FP32 模拟；两种分析各有自己的数据要求和校验入口。

各子目录的 README 记录历史发行包、依赖、硬件和启动命令。模型、训练语料、真实捕获、训练断点和机器上的运行结果需从各自实验环境提供。随源代码保留的第三方许可、NOTICE 和文件校验清单位于对应模块。
