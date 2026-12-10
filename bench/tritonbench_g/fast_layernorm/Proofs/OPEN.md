# 证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FastLayernorm.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 specification equivalence 直接证明原公开判断。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：每个 stage 携带 pid，两侧只启动该 pid 的一个 program（与旧 IO 一致）；IO 为该 stage 的掩码行窗口；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意归约下证明三个 stage 的单 program 程序等价。
- **证明路线：** 复用实际 SourcePair.forward_exec / backward_exec 和 KernelReference、KernelOutputs 的行公式及 frame。RoundedRowMemory、RoundedRowSafety 将旧默认精度 wrapper 替换为真实 RoundedKernelPair.backend，保留每个实际 cast、load、literal 与规约位点；实际零字面量跨 slot 的等式来自 r.round_none_zero。对 affine 两个 source，RoundedAffineOriginal / RoundedAffineCandidate 用旧 carry loop invariant 构造真实整个签名循环的运行；对应 Safety 文件证明每个实际 load/store（包括独立的 weight_count、bias_count mask）。RoundedFrame 给出真实写回及外部 frame。公开 equivalence 分三 stage 直接证明。
- **范围：** 仍仅是每个 stage 所选定 pid 的一个 program，不是独立完整 grid。不存在新增数值假设。
- legal_inputs 提供满足整表与 StandardInputs、公开合法输入的实际见证；所有结论经 #axiomsClean。未提供 GPU 加速计时，规则语义等价不表示无条件 IEEE 逐位相同或运行更快。
