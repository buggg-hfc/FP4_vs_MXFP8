# OLMoE 写回 BF16 后的算子指标

从完整仓库的根目录运行。以下三种入口沿用原有模型、数据、优化器和设备配置。B200 预训练和 H20 SFT 的 BF16 主轨迹在原诊断采样步，以相同激活、权重、上游梯度回放四个方案。每个选中的线性层、专家和 rank 在第一个 microbatch 上采集完整的前向 Y、输入梯度 dA 和局部 dW。前向取矩阵乘结果，若该层含 bias，取值在加 bias 之前。

```bash
RUN_NAME=b200-writeback bash olmoe/run_applied.sh pretrain train bf16
RUN_NAME=sft-writeback SHADOW=1 bash olmoe/run_applied.sh sft train bf16 0,1
```

训练输出目录由原启动器打印。预训练的 `RUN_NAME` 会按原约定追加 `-temporal-v3`。将 `RUN` 指向包含 `run.json`、`checkpoints/`、`applied_bf16/` 的**格式目录**（上述两例为 `bf16/`），可以直接生成报告和已有的训练/验证曲线。

```bash
python3 -m unified_metrics --input "$RUN/applied_bf16" --curves "$RUN" \
  --trajectory shared_bf16 --out "$RUN/writeback-report"
```

`DIAG_EVERY`、`DIAG_LAYERS` 和 `DIAG_EXPERTS` 由原启动器解释。新指标对每个入选算子的全部输出坐标做分块统计。每侧输出先各自舍入到 BF16，3MM 先完成三个乘积求和。dW 在写回后按参考幅值做四个排名段，同时沿实际采样步对同一参数坐标累计有符号误差。每个时间点记录有效的 `sampled_steps`，空闲专家没有新观测。若运行单一低精度方案的训练，输出标记为 `own`；BF16 共同输入回放标记为 `shared_bf16`。拟比较同一组局部输入时选择后者。

## 用已有 B200 最终权重回放一个采样点

```bash
export BF_RUN=/path/to/original/seed6198/bf16
export OLMOE_CODE=/path/to/original/training/code
export REPLAY_OUT=/path/to/new-endpoint-replay
bash olmoe/run_applied.sh endpoint replay
python3 -m unified_metrics --input "$REPLAY_OUT/applied_bf16" \
  --trajectory endpoint_bf16 --out "$REPLAY_OUT/writeback-report"
```

终点回放要求保留终点 checkpoint、原语料和匹配的 rank 拓扑，只观测该终点的权重和一个 microbatch。全程的 dW 累计曲线需要在各采样步保留写回后的参考和候选对，或按原采样计划重新执行。旧 FP32 报表的均值和计数不足以恢复 BF16 相等率、几何 ULP 和新排名段。B200 旧 read-only 回放的其他条件见[终点回放说明](../pretraining/B200_OLMoE_Metrics_v2/README.md)。

## 中断与空间

训练中的本步摘要在模型 checkpoint 成功提交后才出现在 `applied_bf16/records/`，提交间隔沿用原训练设置。工具以每个 rank、方案、层和专家为单位维护 dW 跨步累加矩阵，为模型仍保留的各代 checkpoint 保存对应状态。每套累计矩阵约需所选 dW 参数元素数 × 候选方案数 × 8 字节，每个 rank 独立计量。旧工作簿和原有时间累计文件仍按原项目协议写入。恢复训练时应一并保留模型 checkpoint 和同一格式目录下完整的 `applied_bf16/`。从尚无新采集状态的中途模型 checkpoint 首次启用时，时间和只覆盖启用后的有效采样步。

`identity.json` 记录模型运行的指纹、采集启动时的模型步数，以及统一统计、时间累计和 OLMoE 采集代码的 SHA-256。续采沿用同一身份，旧的 FP32 汇总和新记录各自保留原口径。模型发布 checkpoint 时一起对齐数值摘要和累计状态；终点回放在全部 rank 写完后一次发布整个结果目录。
