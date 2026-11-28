# Historical IntraOrth Variant

本文档记录 SLIP-RS 中 IntraOrth（Intra-superclass Orthogonality）的早期实验实现。这里描述的版本指配置
`instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin`，不包含历史上尝试过的 CON、LoRA、style exchange、RPN coverage、task-nullspace 等其他模式。

## 1. 训练设置

- 检测任务：单类别 `vehicle`，背景为 `background`。
- ConvNeXt：全部参数解冻。
- LoRA：关闭（`lora_r = 0`）。
- 文本编码器：冻结。
- `CON = 0`。
- `IntraOrth = 0.10`。
- IntraOrth 只在训练阶段计算；推理阶段只使用普通检测分支。
- car 和 SUV 在细类组统计中合并，组映射为 `[0, 0, 1, 2, 3]`，对应 `car/SUV`、`van`、`truck`、`bus`。

参考配置：

`mmdetection_sliprs/sliprs_configs/slip-rs_convnext-l_vehicle_ood_freight_known_hardnegvisualaxis_intraorth010_teacherhardnegceiling001_nolora_e1.py`

## 2. 特征流

输入图像经过：

`Image → ConvNeXt → FPN → RPN → RoIAlign(7×7) → shared FC → fc_cls → 512-D RoI embedding`

设第 `j` 个 GT 对应的正 RoI 特征为 `fⱼᵢ`。这些特征首先经过 `fc_cls` 得到 512 维语义向量，再进行 L2 归一化：

`zⱼᵢ = fⱼᵢ / ‖fⱼᵢ‖₂`

普通检测损失仍使用 sampler 产生的全部正负 RoI。IntraOrth 只使用正 RoI，并且每个 GT 目标只选择一个代表特征：

`zⱼ = zⱼᵢ*`，其中 `i* = argmaxᵢ IoU(fⱼᵢ, GTⱼ)`

这样可以避免一个目标因拥有更多重叠 proposal 而获得更大的 IntraOrth 权重。

代码位置：

`mmdetection_sliprs/mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py`

## 3. 冻结的视觉 vehicle/background 轴

IntraOrth 不直接使用细类文本向量构造判别轴，而是使用训练前离线计算的视觉轴。设：

- `p₊`：训练集 GT RoI 的 vehicle prototype；先在每个细类组内求均值，再对组均值求均值；
- `p₋`：训练集 hard-background RoI 的 background prototype；这些 RoI 满足与 GT 的 IoU 为 0，并按 vehicle/background 分数选择最难背景样本。

视觉任务轴为：

`a = normalize(p₊ − p₋)`

其中 `a` 是 512 维的冻结向量，表示视觉空间中的 vehicle/background 判别方向。

构建轴时使用的 hard negative 逻辑是：

1. 从 RPN proposals 中移除与 GT 重叠的 proposal；
2. 用 vehicle/background 检测分数计算背景难度；
3. 每张图选择分数最高的 hard-background proposal；
4. 先对图像内 hard-background RoI 求均值，再跨图像求均值；
5. 用 `p₊ − p₋` 并归一化得到 `a`。

轴在训练过程中不更新，也不由 IntraOrth 反向修改。

轴文件：

`mmdetection_sliprs/work_dirs/_frozen_visual_axes/atr_umod_freight_known_sliprs_l_gtpos_hardbg_axis.pth`

## 4. 跨组 mutual-nearest 配对

对一个 batch 中每个 GT 的代表特征 `zⱼ`，记录其细类组 `gⱼ`。IntraOrth 配对满足三个条件：

1. 两个对象来自不同 group；
2. 对每个对象，按余弦相似度选择最近的异组对象；
3. 只有互为最近邻的对象对才保留。

余弦相似度为：

`sim(j,k) = zⱼ · zₖ`

异组限制为：

`gⱼ ≠ gₖ`

如果 `j` 的最近异组对象是 `k`，同时 `k` 的最近异组对象也是 `j`，则得到 pair `(j,k)`。

同组对象之间不会配对；没有有效 pair 的 batch 不产生 IntraOrth 梯度。

这种配对的含义是：只用视觉上已经相似、但细类组不同的车辆作为共性证据，不强迫所有细类车辆聚成同一个 prototype。

## 5. IntraOrth loss

对于 pair `(l,r)`，分别计算两个代表特征在冻结视觉任务轴上的投影：

`mₗ = zₗ · a`

`mᵣ = zᵣ · a`

要求跨组相似车辆在 vehicle/background 方向上的视觉 margin 接近：

`L_pair = ((mₗ − mᵣ) / s)²`

其中 `s` 是训练初期观测到的 margin RMS，并在后续保持冻结，用于防止 margin 变小时分母同步变小、导致 IntraOrth 的有效权重隐式增大。

当前 batch 的 IntraOrth 为所有有效 pair loss 的均值，并按出现的 group 做均衡统计。最终加入总损失的形式为：

`L_total = L_RPN + L_cls + L_bbox + 0.10 × L_INTRAORTH + L_teacher`

IntraOrth 的 forward 标量是普通的平方 margin 对齐损失；特殊处理发生在 backward 阶段。

## 6. Endpoint-wise conflict-only backward

直接优化 `L_pair` 可能会损伤某个 endpoint 的 vehicle/background 分类。因此左右 endpoint 分别计算：

- `g_IntraOrth`：该 endpoint 的 IntraOrth 梯度；
- `g_det`：同一正 RoI 的 vehicle/background 分类梯度。

只在梯度冲突时投影：

`若 ⟨g_IntraOrth, g_det⟩ < 0：`

`g′_INTRAORTH = g_IntraOrth − (⟨g_IntraOrth,g_det⟩ / ‖g_det‖²) × g_det`

`否则：g′_INTRAORTH = g_IntraOrth`

实现上，左端使用 `g_IntraOrth`，右端使用相反方向的 `−g_IntraOrth`，然后分别与各自的检测梯度比较。这样不会把两个 endpoint 的梯度先相减，从而避免 pair-level cancellation 隐藏局部冲突。

该处理的性质是：

- 与检测任务同向的 IntraOrth 梯度保留；
- 仅删除与当前 vehicle/background 分类相冲突的分量；
- 不改变 IntraOrth 的 forward loss 数值；
- 不引入新的 loss 权重；
- 当前只保护分类梯度，不包含 bbox regression 梯度。

对应自定义算子为 `_EndpointConflictOnlyMarginIntraOrth`，位于：

`mmdetection_sliprs/mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py`

## 7. Teacher hard-background ceiling

当前最优配置还包含一个独立的 teacher protection 项，不能与 IntraOrth 本体混淆。

冻结的 baseline teacher 在每张图的背景 RoI 中选出 vehicle score 最高的 hard negative。令其 teacher 分数为 `q_teacher`，学生分数为 `q_student`，则：

`L_teacher = [ReLU(q_student − q_teacher)]²`

该项只在学生把 hard background 的 vehicle 分数抬得高于 teacher 时产生惩罚，权重为 `0.01`。

它的作用是抑制 IntraOrth 训练可能引入的背景误检：

- 不约束正 vehicle RoI；
- 不改变 IntraOrth 的配对图；
- 不改变冻结视觉轴；
- 不参与 IntraOrth 梯度冲突投影；
- teacher 参数始终冻结。

## 8. 训练与推理的区别

训练阶段有两条逻辑：

`主检测损失：全部 RPN/RCNN 样本 → L_RPN + L_cls + L_bbox`

`IntraOrth 辅助约束：最高质量 GT RoI → 跨组 mutual-nearest pair → margin IntraOrth → conflict-only backward`

推理阶段只有：

`Image → ConvNeXt → FPN → RPN → RoIAlign → fc_cls → vehicle detection`

IntraOrth pair、冻结视觉轴的辅助 loss、teacher ceiling 都不参与推理计算，因此不会增加推理分支或改变检测输出接口。

## 9. 方法直觉

该方法并不是把所有车辆特征压成一个点，也不是删除所有细类信息。它只做两件事：

1. 对视觉上相似但来自不同已见细类组的车辆，让它们在 vehicle/background 判别方向上具有相近 margin；
2. 如果这种对齐会损害某个 RoI 的正常 vehicle 分类，就只删除冲突的 IntraOrth 梯度。

因此，车辆是否为前景的共性证据被增强，而车身形状、纹理、边缘和定位所需的其他特征尽量交由主检测损失保留。

## 10. 当前实现的边界

- IntraOrth 使用的是目标级最高 IoU RoI，不是 RPN raw proposal 的直接约束。
- IntraOrth 的冲突保护目前只针对分类任务方向，尚未保护 bbox regression 方向。
- 冻结视觉轴依赖训练前提取的视觉 prototype；如果轴质量差，IntraOrth 的收益会受限。
- 一个 batch 中如果没有至少两个不同 group，或无法形成 mutual-nearest pair，IntraOrth loss 为图连通的零张量。
- 当前配置不使用 CON，不能把 `CON` 的 vehicle 文本对齐损失误认为 IntraOrth 的组成部分。
