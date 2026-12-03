# OLMoE 预训练

这些项目比较同一 OLMoE-1B-7B-0924 架构上的 BF16、MXFP8、HiF4 3MM、NVINT4 3MM 和 NVFP4 3MM。每个版本保留自己的训练、模型、量化实现和检查点约定。

| 任务 | 代码与入口 |
| --- | --- |
| B200 训练及沿时间逐坐标累计 dW | [olmoe_native_temporal](olmoe_native_temporal/README.md)，运行 `bash run_native.sh` 的 `check`、`smoke`、`train` 或 `report` 子命令 |
| B200、H800、H20 原生 BF16 主干 | [olmoe_native](olmoe_native/README.md)，`bash run_native.sh train bf16`。同一份代码含[早期 GSM8K 全参 SFT](olmoe_native/README_SFT_H20.md) |
| V100 上的软件量化预训练 R2 | [olmoe_v100](olmoe_v100/README.md)，`bash run.sh smoke`、`bash run.sh data`、`bash run.sh train <scheme>` |
| 已有 B200 BF16 训练的历史统计、终点回放、训练轨迹扩展 | [B200_OLMoE_Metrics_v2](B200_OLMoE_Metrics_v2/README.md)，`bash analyze.sh history` 或 `bash analyze.sh replay` |
| B200 操作工具 | [四卡训练队列](tools/olmoe-ctl.sh)、[八卡工作盘与断点恢复](tools/recover_b200_disk.py)、[全量指标绘图](tools/plot_b200_all.py) |
| 8 卡 torchrun WorkerFix r2 | [修复包](patches/workerfix_r2/)，用于复现当时的独立启动器。使用该修复时，将其中的 `run_b200_workerfix_r2.sh` 和 `b200_workerfix_r2/` 复制到对应训练工程目录，再执行 `bash run_b200_workerfix_r2.sh imports` |
| B200/H20 的 CPython 3.10 离线依赖 | [offline](offline/README.md)，保留安装器、固定依赖来源与 SHA-256 清单 |

从仓库根目录进入 B200 时间累计实验，各参数取决于已配置的 CUDA 环境、训练盘、模型和训练数据。下面只读取帮助并执行不需模型权重的累计回归测试。

```bash
cd olmoe/pretraining/olmoe_native_temporal
bash run_native.sh --help
python -m unittest discover -s tests -p test_coordinate_bias.py
```

按其 README 配好 `OLMOE_WORK`、`PYTHON_BIN` 和分配到本任务的 GPU 后，可运行 `bash run_native.sh data` 准备数据，用 `bash run_native.sh smoke bf16` 验证小模型，再用 `bash run_native.sh train bf16` 开始主训练。各 rank 对每个选定权重位置沿采样步累计有符号误差，详见该版的 [dW 口径与四卡/八卡启动说明](olmoe_native_temporal/README.md)。

旧任务应使用生成检查点的原始项目版本与实验配置。对已完成的运行，可用 `python ../tools/plot_b200_all.py --run "$BF_RUN" --project "$PWD"` 汇总图册。八卡工具中的 `space` 只估算可释放空间，`clean` 会修改工作盘，使用前请检查命令帮助与所选运行。

## 交付版本

| 原始交付 | 仓库目录 |
| --- | --- |
| OLMoE_V100_Pretrain_R2.tar.gz | olmoe_v100/ |
| OLMoE_0924_Native_BF16.tar.gz | olmoe_native/ |
| B200_OLMoE_Metrics_v2.zip | B200_OLMoE_Metrics_v2/ |
| B200_OLMoE_Temporal_Train_v3.zip | olmoe_native_temporal/ |
| B200_8GPU_WorkerFix_r2.zip | patches/workerfix_r2/ |
| OLMoE_B200_Offline_Repair_py310.tar.gz、OLMoE_H20_wgbias_offline_py310.tar.gz | offline/ |
| olmoe-ctl.sh、recover_b200_disk.py、plot_b200_all.py | tools/ |

工程保留各自的 LICENSE、NOTICE 与第三方来源。服务器专属用户路径已换成当前环境、用户主目录或相对路径。两个 torchrun 兼容层通过模块搜索路径载入解包后的 typing-extensions 4.15.0 源码和发布元数据。
