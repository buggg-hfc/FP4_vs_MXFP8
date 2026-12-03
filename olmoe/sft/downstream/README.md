# OLMoE SFT 后的下游正确率

在训练机上离线评测五个已完成的 OLMoE-1B-7B-0924 SFT checkpoint。每个模型使用训练时相同的数值格式，单进程使用一张 H20。默认顺序为 BF16、MXFP8、HiF4 3MM、NVINT4 3MM、NVFP4 3MM。原发布包内有两个固定版本的官方测试集；仓库版请先按 [SFT 入口](../README.md) 准备题集。来源及许可见 `data/NOTICE.md`。

| 任务 | 题数 | 计分 |
|---|---:|---|
| GSM8K main/test | 1,319 | 零样本，沿用 SFT 的英文提示模板，贪心生成，每题最多生成 512 个 token。读取模型生成的首个 `####` 答案行，比对最终数值，忽略合法千分位、末尾小数零等书写差异。缺失或格式不合法计错。|
| ARC-Challenge test | 1,172 | 零样本科学选择题。给定问题，分别给每个候选答案文本打分，报告按选项 token 对数概率之和及按 token 均值选答案的两种正确率。|

GSM8K 衡量同任务未见题表现，ARC 衡量数学 SFT 后的跨任务表现。`accuracy_pct` 是在所选题集上答对的百分比。这里的提示词、答案抽取和选项长度归一化均固定在脚本中，适合在五种格式之间配对比较。对比外部榜单时需对齐这些设置。

## 一张 H20 运行五种格式

将压缩包传到 H20 训练机的 `~/lz/`，在 Bash 执行。`RUN` 指向包含五个格式子目录的正式训练结果。若训练使用了其他 `SFT_WORK`、`RUN_NAME` 或 `TRAIN_SEED`，按实际目录设置 `RUN`。以前导出的绘图报告只有指标；恢复权重需要保留最终 checkpoint 的模型和优化器分片，以及已有 `run.json` 和提交标记。

```bash
cd ~/lz && tar -xzf OLMoE_SFT_Downstream_Accuracy.tar.gz && cd olmoe_sft_downstream
PY=$(command -v python3)
RUN="${SFT_WORK:-/mnt/nvme2n1/$(id -un)/olmoe-sft}/runs/${RUN_NAME:-olmoe_sft_h20}/OLMoE-1B-7B-0924/seed${TRAIN_SEED:-42}"
export PYTHONNOUSERSITE=1
"$PY" eval_downstream.py --root "$RUN" --tasks gsm8k arc_challenge --check
```

出现 `CHECK_PASS` 后先用 BF16 试跑两个任务的前 8 题。示例使用物理卡 6，按分配情况替换。

```bash
CUDA_VISIBLE_DEVICES=6 "$PY" eval_downstream.py --root "$RUN" --schemes bf16 --tasks gsm8k arc_challenge --limit 8
```

正式评测可后台运行。默认没有时间限制。要先取得生成任务的完整结果，可单独传 `--tasks gsm8k`。

```bash
mkdir -p "$RUN/downstream_accuracy"
CUDA_VISIBLE_DEVICES=6 nohup "$PY" -u eval_downstream.py --root "$RUN" --tasks gsm8k arc_challenge \
    >> "$RUN/downstream_accuracy/full.log" 2>&1 </dev/null &
echo "评测 PID=$!"
tail -f "$RUN/downstream_accuracy/full.log"
```

`--code` 默认指向 `~/lz/olmoe-sft-code/olmoe_native`，其中需要保留本次 SFT 使用的 `sft_train.py`、`modeling.py`、`quant_sim/` 等源码。`--model-dir` 默认指向 `/mnt/nvme1n1/wgbias/models/OLMoE-1B-7B-0924`，也可用环境变量 `MODEL_DIR` 指向本地 tokenizer。模型参数读取自各格式最终完成的 ZeRO-3 checkpoint，无需另存一份合并权重。

## 查看结果和续评

| 文件 | 内容 |
|---|---|
| `$RUN/downstream_accuracy/full/accuracy_summary.csv` | 每种格式的正确题数、正确率，以及相对 BF16 和 MXFP8 的同题正确率差（百分点）。完整跑完两个任务共 15 行。|
| `$RUN/downstream_accuracy/full/<scheme>/<task>/predictions.jsonl` | GSM8K 的生成文本、抽取值、金标与逐题对错；ARC 的逐选项得分、预测和金标。|
| `$RUN/downstream_accuracy/full/<scheme>/<task>/protocol.json` | 题集、训练和评测配置、checkpoint 标识。|
| `$RUN/downstream_accuracy/first-8/accuracy_summary.csv` | 小样本试跑的独立结果。|

正式结果筛选 `status=full_test_complete`。`delta_pp_vs_mxfp8_train` 为当前格式减 MXFP8 的百分点差。GSM8K 的 `unparsed_count` 和 `generation_limit_count` 可帮助区分答案格式和输出长度问题，二者可能重叠。`candidate_only_correct_vs_mxfp8_train` 与 `baseline_only_correct_vs_mxfp8_train` 分别表示仅当前格式、仅 MXFP8 答对的题数。

每个批次将逐题记录写盘。退出后台任务可对上面打印的评测 PID 执行 `kill -TERM PID`。换同型号空闲卡后以相同评测参数、同一输出目录重新运行，已保存的完整题目将被保留。修改 batch size、生成长度或设备型号时使用新的 `--out` 目录，同轮比较保持五种格式设置一致。若显存紧张，可统一从 `--batch-size 2 --arc-choice-batch-size 2` 开始。不同格式可分配独立 GPU，用 `--schemes` 指定互不重叠的子集写入同一个汇总目录。

若任务中断或想即时刷新 CSV，可运行以下命令（CPU 即可）。部分完成的行保留题数，完整题集的准确率在完成后写出。

```bash
"$PY" downstream_summary.py --out "$RUN/downstream_accuracy/full"
```

## 多张共享 H20 自动排队

在同一台训练机上运行一个队列，填入已经分配给你的物理卡号。每个格式占用一张卡，依次完成 GSM8K 和 ARC。每 10 秒采样一次；默认要求在至少 30 秒的观察窗口内每次都没有计算进程、显存已用不超过 1024 MiB、GPU 利用率不超过 5%。一张卡满足条件即可先开跑，其余卡稍后空闲会自动加入。已有 CUDA 分配掩码时只允许使用其范围之内的卡。空闲探测与其他用户启动作业之间可能存在竞争，共享集群仍以机房的资源分配为准。

以下沿用前面的 `PY` 和 `RUN`。示例把 GSM8K 改为每张卡 16 题一批，ARC 每组 4 道题、每次前向最多处理 16 个候选答案。五种格式使用同样的参数。输出单独保存，和以前的 batch=8 结果可并存。

```bash
OUT="$RUN/downstream_accuracy/full-gsm16-arc4x16"
mkdir -p "$OUT"
nohup "$PY" -u gpu_queue.py --root "$RUN" --out "$OUT" --gpus 4,5,6,7 \
  --batch-size 16 --arc-question-batch-size 4 --arc-choice-batch-size 16 \
  >> "$OUT/queue.log" 2>&1 </dev/null &
tail -f "$OUT/queue.log"
```

停止队列及其启动的评测进程，用同一个输出目录执行：

```bash
"$PY" gpu_queue.py --out "$OUT" --stop
```

重启时原样执行启动命令即可，可以换允许的同型号 GPU。要从旧版单卡评测的默认参数续跑，使用 `OUT="$RUN/downstream_accuracy/full"`，同时使用 `--batch-size 8 --arc-question-batch-size 1 --arc-choice-batch-size 4`。如果旧的单卡启动命令仍在后台顺序跑这五组，切换队列时先对旧评测 PID 执行 `kill -TERM PID`。仅调整允许的卡号或并发数可以复用同一输出目录；调整 batch 设置时使用新目录。

`--max-parallel 2` 可把同时加载权重或评测的模型限制为两个。`--schemes bf16 mxfp8_train` 可只排指定格式。调度日志记录卡号、格式、启动时间和退出码；各格式完整日志是 `$OUT/queue_logs/<scheme>.log`，所有格式共享 `$OUT/accuracy_summary.csv`。单项出错会记入队列日志，其余项继续。排除故障后可使用相同命令续评。

### 怎样选 batch size

GSM8K 的 `--batch-size` 是每张卡并行生成的题数。可以在同一张空闲 H20 上选同一格式（例如 HiF4），用相同 64 题比较 8/16/32，再以每分钟完成的题数和显存余量选值。此命令直接占用指定卡，开始前确认已分配且空闲。每次基准测试用独立临时目录以测量实际推理，耗时包含权重加载。

```bash
mkdir -p "$RUN/downstream_accuracy"
BENCH=$(mktemp -d "$RUN/downstream_accuracy/gsm-bench.XXXXXX")
for bs in 8 16 32; do
  CUDA_VISIBLE_DEVICES=6 /usr/bin/time -f "batch=$bs wall_seconds=%e" \
    "$PY" -u eval_downstream.py --root "$RUN" --schemes hif4_thr_3mm --tasks gsm8k \
    --limit 64 --batch-size "$bs" --out "$BENCH/bs$bs" || break
done
```

ARC 原始默认一题一组、单次最多计算 4 个选项。多数题只有 4 个选项。新脚本允许跨题拼成更大的批次，在单卡上可直接运行 `eval_downstream_batched.py --arc-question-batch-size 4 --arc-choice-batch-size 16` 并传入原有路径和任务参数。它保留每个选项各自的有效 token 和每道题的选项顺序。
