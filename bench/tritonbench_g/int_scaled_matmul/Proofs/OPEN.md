# 公开 RoundedKernelPair：Unscaled 已证明，Scaled 保留

## VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP

- **结论：部分证明。** `specification equivalenceUnscaled` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明原公开 `originalUnscaled p ≡[R] candidateUnscaled p`。Scaled 子题仍 OPEN，未声明无条件结论或强反证。原 [FPEquiv.lean](../FPEquiv.lean) 的两对题面原样保留。
- **原范围：** 两对 kernel 的完整 grouped grid，任意两侧独立序列化；IO 为整数输入、权重、（scaled 版的）行缩放与输出，原几何、块、覆盖、输出分离条件不变。Unscaled candidate 仅移除 accumulator copy；Scaled candidate 共享块 indices。未提供 GPU 加速计时。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 中 `int_matmul_pair` 和 `int_scaled_matmul_pair`，都原文保留。
- **Unscaled 证明路线：** [RoundedUnscaledDot.lean](RoundedUnscaledDot.lean) 把旧 `BlockWord.backend` 的 total word dot 连接到实际 rounded partial `integerDot`：实际源的 signed-8 cast 保证每个 operand 合法，默认 dot options 受支持，整型结果保留原 32-bit wrap。两侧源的 body 执行及安全等价经任意实际后端验证。 [RoundedUnscaledCandidate.lean](RoundedUnscaledCandidate.lean) 复用旧 CopyFree 完整结果、写回与 safety，将 native Word 扩展至 Ext；[RoundedUnscaledReached.lean](RoundedUnscaledReached.lean) 与 [RoundedUnscaledExecution.lean](RoundedUnscaledExecution.lean) 只在实际到达的 prelude/loop/epilogue 状态连接原源，保持掩码、整数转换、输出和 frame。最终 `GridExecution.compose`、`Geometry.covers` 及 `of_strict_launches_on` 建立完整独立序列化、包括空 grid 的情形。 `legal_unscaled_inputs` 给出实际合法非空 grid 与整表舍入见证，所有公开及关键辅助定理通过 `#axiomsClean`。
- **Scaled 具体缺口：** 旧 `ScaledWord.backend` / `KernelModel.signed32` 在 undefined 浮点转整数位置采用任意 total fallback。当前 rounded backend 的 `floatToInt` 是部分函数：非有限值或截断后超出 signed32 范围返回 none。源的 `acc * tmp0` 随后写回 int 输出，现有标准输入界仅限制浮点 scale，并不保证 32-bit wrap 后的 accumulator 乘以 scale 仍在 signed32 范围；inactive lane 的 undef 也需核对全 tile 转换。不能使用旧 total fallback 来证明当前实际同一后端的成功执行。需要对所有实际转换位置（不只是观察格）证明 finite 和 signed32 转换定义域；其后再连接 Scaled 的实际 slot、loop、独立 grid 和 frame。尚无经过强 comparator 的反例；两侧相同的转换失败本身也不是强反证。不擅加数值规则或公开条件。

- **Scaled 数值片段的已验证证据：** [RoundedScaledRange.lean](RoundedScaledRange.lean) 的 `scale_conversion_gap` 在整表 witness 后端证明 signed8 四项 (-128)×(-128) dot 的真实结果是 65536；scale=32768 符合 StandardInputs 且经实际 FP32 load 保持，65536 转为 FP32 后与 scale 相乘所得值无法转 signed32（返回 none）。该证据仅是实际数值操作片段，不是完整公开程序的反例或执行定理；Scaled 的实际全程序失败与合法 IO 仍待连接。公理审计通过。
