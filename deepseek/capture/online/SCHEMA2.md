# Schema 2 分卷张量及解码

使用 collect_schema2_v3.py 或 verify_schema2.py 检查读取器和当前采集的实际字段、布局与形状。

## 操作数位置

| 核心文件 | BF16 注意力 | MXFP8 注意力 | BF16 和 MXFP8 的专家组件 |
|---|---|---|---|
| `weights.pt` | forward | forward、dgrad | forward、dgrad |
| `activation.pt` | forward | forward、wgrad | forward、wgrad |
| `activation_grad.pt` | dgrad_and_wgrad | dgrad、wgrad | dgrad、wgrad |

表中取值来自 `consumer_role`。前向记录的 `phase` 为 forward，Dgrad/Wgrad 记录的 phase 为 backward。一个变量在不同方向可有独立量化布局，例如 MXFP8 注意力组件的 dY 在 Dgrad 和 Wgrad 侧可能保存为互为转置的视图。BF16 侧同一份共享 dY 与 MXFP8 同方向 Dgrad 视图组成候选。MXFP8 独有的后向布局仍可单独做原值分析。

## 解码口径

1. 从 `identity` 读取精度、step、rank、microbatch、layer 与 module。`records` 中每一条独立描述一次消费，包括 `call_id`、`phase`、`consumer_role`、`payload`、`scale`、`provenance`、`group_list` 等。数据的每个 record 都有自己的真实消费布局。
2. BF16 的 `payload.raw` 是按字节保存的数组，`dtype`、`shape` 指定其原始类型和逻辑形状。例如 [5120, 1280] 的 BF16 权重在探针中具有 [5120, 2560] 的 uint8 视图，每两个字节共同表示一个 BF16。读取时恢复逻辑连续值，保留原始 stride 作为来源信息。BF16 记录的 scale 为 None。
3. MXFP8 的原始元素是 FP8 字节，探针中为 E4M3FN。由 `provenance.producer_id` 找到 `metadata.producer_events` 中的同一事件，使用事件的 dtype、量化轴、block size、payload 和 scale 来源形状。将各自消费布局反变换到生产者坐标，恢复 E8M0 scale，逐块乘以 FP8 元素，再把结果变换回消费布局。正式数值分析按既有实验约定将反量化结果舍入 BF16。
4. 成对 scale 布局在量化轴上每 64 个元素存放两个 32 元素块尺度。设备的 grouped MX 算子沿二维载荷第 0 轴分专家，每个专家重新起块。若第 g 个专家（从 0 开始）的区间为 [start, end)，其第一对尺度位于 `start // 64 + g`。专家多、分组为空、行数跨 32/64 或容量留尾时均需使用真实边界。尺度占用只对使用过的逻辑块计数，未使用的 padding 不进入其分母。
5. 对分组权重，用 `expert_global_ids` 将专家轴映射为全局专家号。A 和 dY 根据组边界及当前布局选取各专家有效 token，能按全局专家筛选和比较。相同全局专家和 shape 只建立候选，路由后的 A/dY 逐坐标误差还要求样本和专家内行序具有依据。路由张量、量化参数、未使用的容量行不应当作模型激活。

这次采样揭示了操作数角色和数据布局。元素值、误差范围、逐层 P99.9、峰度和分布图由 `analyze.py analyze` 在真实分卷上计算。训练质量的现有独立指标为 30 步平均绝对相对 loss 偏差 1.04657%，阈值 0.5%。最大偏差出现在 step 3（1.961195%），该步没有操作数快照。
