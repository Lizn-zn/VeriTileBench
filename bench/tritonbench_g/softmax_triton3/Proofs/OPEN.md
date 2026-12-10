# 证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 specification equivalence 直接证明原公开判断，不新增前提。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：p 为自由参数，两侧只启动第 p 行的一个 program（清空寄存器，与旧 IO 一致）；IO 为该行的掩码输入、可选 mask 行与输出；admissible 保留旧定理的 0<B<2^32 条件。旧定理的 DIV-MUL-RCP 数值关系属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 DIV-MUL-RCP 数值规则下证明两份单 program 源码条件等价（非无条件 IEEE 位相等）。

- **证明路线：** 复用 Legacy 的实际 numerator/denominator 表达式，将原版和 guarded candidate 的真实源码执行接到当前 RoundedKernelPair.backend，而不是旧默认精度包装。实际 FP32 exp 及任意 reduction tree 的有限输出都在 (some .fp32, .real) 的 grid 内；B < 2^32 使 runtime finite-count 不可能回绕；实际未标记的比较字面量 1 由 near/finite 合同得出为正，不假定其逐位等于 1。只有 count=B、分母有限且不小于该正值时使用整表 DIV-MUL-RCP；其它分支仍执行原除法。
- [RoundedExecution.lean](RoundedExecution.lean) 的 actualOriginal/actualCandidate 构造成功实际执行；[RoundedMemory.lean](RoundedMemory.lean) 证明所有分支的完整 typed memory 相同，[RoundedSafety.lean](RoundedSafety.lean) 从公开 bounds 导出双方实际访问安全和原输出窗口外 frame。公开结论用 of_equivalent，保留实际 pid、clearRegisters 和全部活跃窗口。
- legal_inputs 提供符合整表及 StandardInputs 的非空合法输入。公开证明和辅助结论均有 #axiomsClean。
- **范围限制：** 仅原公开选定行 program（不是整个独立调度的 grid）。这是规则表语义等价，不是无条件 IEEE FP 位相等或性能结论；未提供 GPU 加速计时。
