# 证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryEmb.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 specification equivalence 直接证明原公开判断。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pids 为自由参数，两侧只启动该 program 的一次调用（与旧 IO 一致）；IO 为该 program 读取的 Q/K 半部与 cos/sin 系数及四个输出半部；admissible 保留旧定理的 shape.Valid 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生节点代数与指令模型、空规则集下证明两份完整单次调用等价。
- **证明路线：** 直接用 Legacy Candidate.execution_equiv 的任意后端源级乘法索引交换，实际 RoundedExecution 将每个 FP32 load 和 split mul/sub/add 保留到 Q-before-K 的实际 memory 表达式；RoundedSafety 给出实际 coefficient/payload 的所有 load/store 访问安全。复用 IO 的 payload_bounds、coefficient_bounds 和 outside_typed，原 frame 通过完整四次 mask scatter 证明。两侧真实单 program 的状态完全相同。
- **范围：** 仍仅是公开任意 pids 的原单 program；保留 shape.Valid，无新增精度/数值规则。
- legal_inputs 提供满足整表与 StandardInputs、公开合法输入的实际见证；所有结论经 #axiomsClean。未提供 GPU 加速计时，规则语义等价不表示无条件 IEEE 逐位相同或运行更快。
