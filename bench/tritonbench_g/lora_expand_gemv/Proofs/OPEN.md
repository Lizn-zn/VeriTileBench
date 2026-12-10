# 公开 RoundedKernelPair 题目：已证明等价

## VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.RoundedFP

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence (g : Geometry) (R : Rules)` 直接证明原 [公开 FPEquiv.lean](../FPEquiv.lean) 的 `original g ≡[R] candidate g`，不增加任何额外条件。
- **原范围：** 完整输出列 × batch grid 的所有 program，原适配器索引、FP32 激活、FP16 权重、旧输出和输出 IO；原几何与索引条件（存在 raw 索引表且被选条目等于公开输入）保持不变。也包含 `g.N=0` 的空 grid。旧模型的符号标签输入域不进入新题。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 的 `grid_equiv` 原文完整保留。复用 `Pair.original_split` / `candidate_split`、`length_one` 与旧几何定理。[RoundedPair.lean](RoundedPair.lean) 的 `kernel_run`、`kernel_safe` 将旧 Word 后端下的 CSE/单位 split 连接推广到任意载体/后端；每个实际 program 均有 N>0，故 cdiv(N,N)=1。
- **实际舍入执行：** [RoundedExecution.lean](RoundedExecution.lean) 的 `source_complete` 保留 -1 立即跳过、EVEN_K、实际 FP32 激活 load/FP16 cast、signed 权重地址及掩码、ADD_INPUTS 开关引起的不同半精度 multiply/reduce site（some .fp32 或 none）、最终 FP32 cast/add。归约由公开后端的 `Plans.sums` 实例化，未选择特殊归约顺序或添加数值法则。
- **完整 grid：** [RoundedGrid.lean](RoundedGrid.lean) 的 `grid_execution` 复用旧 `offset_injective` / `coverage`，每个 writer 读取只读 X/W/metadata 及同一格旧 Y，跳过分支保留该 cell；任意顺序成功、同一输出 cell、完整外部 frame。[RoundedSafety.lean](RoundedSafety.lean) 的 `source_safe` 与入口证明中的 `schedule_safe` 从公开 InBounds 及 metadata 合同证明实际访问安全。最后用 `of_strict_launches_on` 及 `schedule_congruence` 连接两侧独立序列化。
- **非空性与公理：** `legal_inputs` 给出实际非空 1×1 grid 的合法 adapter、FP32/FP16 零输入及整表 `nearestExactSingle_admitsTable`（含 MMA-ADD-ZERO），满足 StandardInputs、InBounds 与 InputCells。公开定理、见证和关键辅助定理的公理检查仅标准允许基底。
- **性能限制：** 原 candidate 为 unit-split 特化，未提供 GPU 加速计时；该等价证明不是 GPU 实测性能结果。
