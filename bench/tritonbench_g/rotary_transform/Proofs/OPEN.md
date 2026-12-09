# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryTransformTileChecked.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（沿用旧 native IO 的 program id 与 numPids；空形状不启动）；IO 为旧 native IO 的六个输入，输出窗口取旧 IO 的结果读取窗口（整行，含直通尾部），故两侧整行结果都被比较；admissible 为旧定理的配置有效性与元数据/直通尾部域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 native 指令集与 cu64/off64 选择，在有效配置与域条件下证明完整 grid 的结果读取等价。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 复用旧实际源码成功执行的分解，保留每次真实 FP32 load、cast、literal、加减乘与取负，给出实际 tagged-memory scatter。 [RoundedLocal.lean](RoundedLocal.lean) 复用旧逻辑 Work/地址的分离与 readback，将真实写回连接到旧几何。 [RoundedSchedule.lean](RoundedSchedule.lean) 证明任意 CTA 顺序保持未执行 Work 的输入并完整写回，保留 raw frame 和 metadata；公开证明复用 IndexCSE 严格执行/安全等价并用 `of_strict_launches` 比较两侧独立任取的序列化。
- **范围：** 完整 3D grid，包括 varlen/offset tensor、interleaved/split、conjugate、inplace、两个整数宽度和空 launch；未旋转的尾部原样保留。无新增数值条件；`legal_inputs` 给出承认整表的标准输入见证。公开证明与见证均接受 `#axiomsClean`。未提供 GPU 加速计时。
