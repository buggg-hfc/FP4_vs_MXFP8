# SFT 详细指标 v2 验证记录

这些检查使用合成 tiny fixture，只验证工程行为，不代表正式 OLMoE/GSM8K 精度结果。

- Python 3.12，PyTorch 2.8.0 CPU，Transformers 4.51.3。
- 21 个回归用例中 19 个通过。几何公式、微小正交误差、完整张量不受坐标上限限制、Wgrad 分位段守恒、层/专家明细、NA、候选自身轨迹、四格式 shadow、reentrant checkpoint 去重、v1/v2 读写、原子重复写、恢复裁剪、报表和双 rank 载荷聚合均有覆盖。
- 两个真实 Gloo 双进程检查因执行环境禁止本地 socket 而跳过，未将模拟载荷验证视为真实通信验证。
- CPU tiny BF16 共运行 3 次优化器更新：先到第 2 步保存，重启后从第 2 步恢复到第 3 步。自身轨迹及四个 shadow 目录均恰好包含步骤 1、2、3。
- 用真实日志生成了完整 XLSX/HTML。四张新增表均包含 BF16 自身以及全部四个 `bf16/shadow/<格式>` 的明细。
- 对照运行关闭诊断及 shadow。逐步 CE 与开启诊断的运行一致，最终 state_dict 的 45 个张量逐元素完全相同。
- 原 `quant_sim/quant_formats.py`、`quant_sim/quant_linear.py` 和 `modeling.py` 的内容保留。
- 已检查 Python 语法和 `run_sft_h20.sh` 的 Bash 语法。

H20/CUDA/NCCL/ZeRO-3 不在本地验证环境中，正式启动前运行：

```bash
bash run_sft_h20.sh smoke 6,7
```

回归测试：

```bash
python -m unittest discover -s tests -v
```

只有运行环境明确禁止本地 socket 时，才设置 `OLMOE_SKIP_GLOO_TESTS=1` 跳过真实 Gloo 测试。正式运行步骤与数据/模型路径见 `README_SFT_H20.md` 首节。
