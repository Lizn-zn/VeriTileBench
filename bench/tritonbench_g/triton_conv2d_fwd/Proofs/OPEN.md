# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.Conv2d.RoundedFP

- **结论：证明完整三轴 grid 等价。** `RoundedFP.equivalence` 直接证明现有公开命题，覆盖全部 FP16/FP32 operand 和 TF32 flag 分支。
- **证明路线：** 从实际 rounded backend 选取 Legacy `KernelHalf.Dot`、`KernelDefault.Dot`。半精度 typed dot 的 adapter 逐字段相等；FP32 typed dot 只在真正的 `allowTF32 := some flag` 调用上证明成功及相同解释。逐段检查 source prelude、c 循环体、epilogue；通过 `range_backend_congruence` 和新增的 `counted_loop_backend_congruence` 把 h/w/c 嵌套循环接到实际 trace safety 和执行，保留原始 split dot/add（不使用旧 compiler contraction 的代数假设）。
- **完整网格：** 复用 `KernelGrid.run_correct`、`owner_mem`、真实 mask 源访问窗口与 `Pair.kernel_run/kernel_safe`；`of_strict_launches_on` 处理两侧各自独立的三轴合法 perm。所有 typed FP32 输出及完整 exterior frame 一致。
- **范围、证据与公理：** 保持现有 `Valid s` 条件、strided input/weight 读窗口、完整 output grid；`legal_inputs` 给出非空、符合 StandardInputs 的整表准入舍入见证。无新增数值规则，未提供 GPU 加速计时。等价定理与见证均有 `#axiomsClean`。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整三轴 grid（含冗余的分组特征 program）上以任意顺序启动所有 program；IO 为输入、权重与输出张量（按实际步长）；admissible 保留旧定理的形状合法性条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意数值运算与任意标志下证明两份完整 grid 程序等价。
