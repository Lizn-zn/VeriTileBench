# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.IndexSelectCat.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `(rowPid, colPid)`；IO 与 RealCorrect 的 gatherIO 相同（INT64 行索引与其选中的源单元，输出窗口），这里在 Ext 上重写了同一份定义；admissible 保留 RealCorrect 的目标唯一性条件。旧陈述只比较单个 kernel 的整块内存，这里落到公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块内存上等价，不假设任何浮点改写。
- **证明路线：** 复用 Legacy 的 `Rewrite.execution_eq` 比较实际整数索引交换及完整执行，利用 `TypedGather` 的写回和 `LogicalIO.input_offset` 连接 signed-index 读取的公开 IO。重放实际 `M.fp32Load`、原版/候选访问安全、frame 和成功执行（不使用旧 identity-load backend），通过 `of_one_program` 证明。
- **范围：** 固定 `(rowPid,colPid)` 单次 program，保留 active mask、signed index、原输出分离条件。无新增数值条件，`legal_inputs` 给出整表和标准输入的非空见证；公开结论与见证均接受 `#axiomsClean` 检查。未提供 GPU 加速计时。
