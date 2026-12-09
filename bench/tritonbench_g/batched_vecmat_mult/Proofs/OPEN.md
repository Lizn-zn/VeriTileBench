# 结论：已证明公开 RoundedKernelPair 等价

## VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP

- **公开结论：** [FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence (p : Parameters) (R : Rules)`；保持现有 `SourceGraph.InputsSeparate p` 与公开 IO，完整比较双方独立任意允许的二维 grid 序列，对全部承认规则表的舍入及 plans 成立。
- **原范围保留：** 真实 wrapper 的 floor-grid 为 `(M/BM) × (N/BN)`，K-loop 为 `K/BK`。不将该题变成单次 pid=0，也不声称未启动的尾部 tile 被计算；对公开 IO 中未被实际 writer 覆盖的格子，证明两侧保留同一初始 cell。包括空 grid 和 K=0，未增加尺寸约束。
- **旧证明：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 原样保留，`block_first_strict` 及其 Expr graph 只作为源/几何证明复用基础，不把旧表达式 contraction pass 当成所有舍入的数值等式。
- **实际运算：** [RoundedModel.lean](RoundedModel.lean) 明确实现真实 `.fp32` cell 读入、带精度 slot 的 FP32 乘法与 typed reduction、转入 `.real` 的 cast、未标记默认 slot 的外层 add、尾部 `.real → .fp32` cast。`add_comm_actual` 对 Ext 的实际 add（含非有限值）证明交换，再应用同一舍入；不要求结合律或 FMA。没有把不同舍入槽认作相等。
- **执行及安全：** [RoundedExecution.lean](RoundedExecution.lean) 按 Legacy 的源 body 分解，针对两侧真实 kernel 证明每轮寄存器/内存不变量；[RoundedComplete.lean](RoundedComplete.lean) 连接真实 counted loop、完整 typed store/readback 与 frame；[RoundedSafety.lean](RoundedSafety.lean) 复用旧模板实际窗口地址界限和 trace safety 对全部迭代。
- **完整独立 grid：** 主定理复用原 `coordinate_bounds`、`output_address_unique` 与通用 `serialization_mapped` / `schedule_writes`；输入区域 A/B 与 output 分离，不要求两侧序列相同，精确比较完整 cell 并覆盖未写格子的 frame。
- **公理和见证：** [RoundedWitness.lean](RoundedWitness.lean) `legal_inputs`：完整规则表、非空 grid、标准输入/合法精确 cells、边界与区域分离；所有关键证明含 `#axiomsClean`。无新规则或公开数值条件；未改原题、源或 Legacy。
- **性能：** 候选为已有 block-first 交换运算顺序；未提供 GPU 加速计时，不声称 GPU 实测。
