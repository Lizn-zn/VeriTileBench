# 公开 RoundedKernelPair 题目：已证明等价

## VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 中的 `specification equivalence` 直接针对 [公开 FPEquiv.lean](../FPEquiv.lean) 中实际的 `original ... ≡[R] candidate ...`；不是旧模式专用的空规则判断。
- **原范围：** 完整 batch × chunk × head block grid。两侧独立、任意允许的 Serialization，`Sizes c` 仍为公开输入前提，保留可选 bias、softplus、运行时 clamp 上下界、mask、尾部 padding 以及两个输出（prepared dt 与 cumulative sum）的所有活动 cell 与 exterior frame。没有增加输入条件或数值规则。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 原文保留，旧 headline `chunked_cumsum_scaleFirst_equiv`。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 复用原 tile 执行与 access-safety 几何引理，将旧 PrefixPlan 专用回调替换为实际 backend 的 `scan none` 操作；精确使用源码的 precision slot（masked load 的默认字面值与输出 store 为 untagged cast/literal，而其余 FP32 算术保持相应槽）。`sourceRun`、`sourceRun_mem` 与 `source_traceSafe` 分别给出真实成功执行、完整内存结果及安全。旧 PrefixPlan 没有 arbitrary zero padding，故没有将其等同于 `Plans.scans`。
- **两个源码的连接：** [RoundedSourcePair.lean](RoundedSourcePair.lean) 的 `rounded_mul_comm` 和 `kernel_congr` 在任一实际 rounded model 上证明两侧完整 Option 执行相等、TraceSafe 等价。乘法交换由扩展实数运算本身的交换律证明，包括特殊值；不需要新增数值规则。Scan 保留该后端的实际 arbitrary reduction plan，未要求固定树或替代为精确实数求和。
- **完整 grid：** [RoundedMemory.lean](RoundedMemory.lean) 建立输入不变、两个已写输出的读回和每个 tile 的外部 frame；复用旧 `other_tile_outside`、`cover`、`out_packed`、`scatter_readback`、`scatter_frame` 以及通用 `schedule_writes`、`schedule_congruence`、`of_strict_launches_on`，任取两侧独立顺序均实际成功且安全、输出 cell 完全相等并保持原 frame。此前仅证明 source congruence 的 OPEN 缺口已闭合。
- **非空性、公理：** `legal_inputs` 给出具体 1×1×1 合法输入、整表 `nearestExactSingle_admitsTable`、StandardInputs、公开 admissible、InBounds 与 InputCells。所有公开结论及相应验证定理均通过 `#axiomsClean`（仅 propext、Quot.sound、Classical.choice）。
- **性能：** 保留已有 scale-first candidate；未提供 GPU 加速计时，等价证明不代表实测更快。
