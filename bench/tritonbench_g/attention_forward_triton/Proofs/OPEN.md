# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明未更改的 [公开入口](../FPEquiv.lean) `original p ≡[R] candidate p`。源级比较仍是完整 3D attention grid，候选仅 hoist invariant head mask；原分离 regions 条件和输出地址注入条件仍为公开 admissible。未删改旧定理 `attention_head_mask_equiv`。

- `RoundedBodySteps.lean` 给出实际 `Rounding`/`Plans` 的 `Dot` adapter，并用 `body_steps` 逐条核对原版真实源码 21 条 loop body 的实际 backend step，包含默认 TF32 QK、typed FP16 P/V、FP16 PV dot、FP32 online carry，保留实际无 tag 的 half cast slot。`RoundedHoistedSteps.lean` 对候选独立证明其全部实际 loop body 行为。未把任一新计算规则当成公理。
- `RoundedBodySafety.lean`、`RoundedHoistedSafety.lean` 对实际每一条 loop body 的 trace-safety 连接，`RoundedEdges.lean`、`RoundedHoistedEdges.lean` 覆盖整个 pre/post、runtime argument、FP16 output cast 和全部 masks。
- `RoundedConnection.lean` 从逐条连接组合 list 和动态 range，得到原版及候选真正完整源码的 `source_congr`/`hoisted_congr`（执行含失败和安全语义）。`RoundedGrid.lean` 通过 `serialization_mapped`、`schedule_congruence`、Legacy `RawKernel.grid_result`/`HoistedWhole.grid_result` 及 `schedule_safe`，分别任取原版/候选完整 grid 的合法排列，证明两边安全成功、真实 FP16 tagged output cells 一致且整个 exterior frame 保留。不依赖固定列举顺序，也不使用容量或输入值以外的新前提。
- `RoundedWitness.lean` 的 `legal_inputs` 给出 B=H=length=1 的合法非空 grid、完整相容输入、容量和整表 `nearestExactSingle_admitsTable`（含 MMA-ADD-ZERO）见证。关键结果及公开定理经 `#axiomsClean`，仅标准 Lean 公理。

**范围说明：** 当前选定源精度及头宽 96、原来记录的 block 128×64、实际 FP16 输出与公开 IO 布局；保留原 `outputPrecision` metadata 不改变题面。结论不扩展到未登记 attention variants，也不表示 IEEE 任意实现的 bitwise guarantee。候选未提供 GPU 加速计时；未声称 GPU 实测或速度提升。
