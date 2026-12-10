# 公开 RoundedKernelPair 题目：已证明等价

## VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence` 直接证明 [公开题面](../FPEquiv.lean) 的 `original ... ≡[R] candidate ...`。
- **原范围：** 仅比较指定 PID 的单次 program，包含该行的全部 chunk 循环、所有现有 Config、尾部 mask 和活动输出 cell；没有扩大到整个 host grid，也没有删去原有的零长度或任意未指定尾部值。公开 admissible 不新增条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原有 `memory_equiv` 与有限 carry 守卫完整保留。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 复用旧 `FPRow.parts`、`Ready` 和 `Frame`，将实际 Structural 执行与循环归纳直接连接，不使用旧 `withDefaultPrecision` wrapper。[RoundedPair.lean](RoundedPair.lean) 的 `ports_backend` 证明真实 typed scan 与 sum callbacks 安装后恰为实际 rounded backend，保留所有允许的 scan/sum plan、精度槽和未指定 padding。 `good_rounded` 由扩展实数的严格加法交换律给出实际 FP32 rounded-add 交换，包括中间特殊值，无需新增 finite carry 条件；`body_eq`、`loop_eq`、`execution_eq` 给出完整两源执行结果相等，而非仅末次 carry 不可观察。
- **实际安全与公开连接：** [RoundedSafety.lean](RoundedSafety.lean) 证明每次循环的实际 TraceSafe；由公开 InBounds 推出 load/store bounds，通过 `of_one_program_on` 连接两边实际成功执行、所有输出 cell 和完整外部 frame。
- **非空性与公理：** `legal_inputs` 提供具体整表准入的合法标准输入、公开 InBounds 与 InputCells，使用 `nearestExactSingle_admitsTable`；公开结论、见证和关键辅助定理均通过 `#axiomsClean`，仅允许的标准公理。
- **性能：** 沿用既有 sum-left candidate，未提供 GPU 加速计时。
