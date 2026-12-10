# 公开 RoundedKernelPair 题目：已证明等价

## VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.RoundedFP

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence` 直接证明原 [公开 FPEquiv.lean](../FPEquiv.lean) 的 `original h ≡[R] candidate h`，不增加额外条件。
- **原范围：** 完整 batch × output row grid（每个 `Geometry.Program h`），原 `Call` 合同及 `PublicIO.Valid` 元数据（-1 或非负）保持不变；原 signed metadata、-1 跳过、EVEN_K、ADD_INPUTS、FP16 权重及结果计算、全部 mask 和输出 slice 均保留；包括 `h.N=0` 空 grid，不把指定 program 声称为整个 grid。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原 `output_first_strict` 及其 concrete native model 保持原文。
- **实际舍入槽连接：** [RoundedExecution.lean](RoundedExecution.lean) 使用原源码分解，移除旧 default-precision wrapper，通过实际 `M.fp32Load` 保留 masked X 的 FP32 默认槽；显式 half load/cast 与 mask literal 使用真实 untagged 槽。FP16 multiply/reduce 保留 ADD_INPUTS 时 `some .fp32` 与非 ADD_INPUTS 时 `none` 的不同 site；最终 FP32 cast/add 保留原槽。公开结论中 `Actual.machine M red=M` 由后端真实 `reduceSumTyped` 的 `Plans.sums` 直接给出，没有假定另一种舍入或固定 reduction tree。
- **两侧实际执行连接：** 复用旧 `PairConnection.source_pair`（完整源码执行和 safety congruence），真实扩展实数加法交换（含特殊值）证明 `AdditionCommutes`，不新增数值规则。实际成功执行及 `iteration_memory` 由原单次有符号循环和 mask 证明，非 -1 程序写入唯一输出格，-1 分支无写入。
- **完整 grid：** [RoundedGrid.lean](RoundedGrid.lean) 的 `grid_execution`、`step_other_value` 与原 `Geometry.programs_unique` 给出各个 `Y` writer 与只读 X/W/metadata 的一致性；含旧 Y 输入时其他 program 不改变该 writer 的 old value。[RoundedAccess.lean](RoundedAccess.lean) 的 `source_safe` 与 [RoundedIOSafety.lean](RoundedIOSafety.lean) 的 `schedule_safe` 从原 PublicIO InBounds 和 IndexBinding 证明每个实际访问。通过 `serialization_mapped_injective`、`schedule_congruence` 与 `of_strict_launches_on` 任意两侧独立序列化都安全且成功，完整输出 cell 相等、外部 frame 不变。
- **非空性与公理：** `legal_inputs` 给出一个实际 batch/row、有效非负 adapter 以及 ADD_INPUTS 的合法输入、整表 `nearestExactSingle_admitsTable`、StandardInputs、InBounds、InputCells。公开声明、见证及关键辅助定理公理检查仅标准允许基底。
- **性能：** 保留已有 output-first candidate，未提供 GPU 加速计时；上述结论不是 GPU 实测加速报告。
