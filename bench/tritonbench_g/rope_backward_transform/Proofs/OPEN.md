# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RopeBackwardTransform.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动旧行调度里的全部行 program（旧 IO 按逆序串行执行同一列表；新语义下同一 launch 内顺序任意）；IO 为旧 IO 的四个输入，Q/K 原地更新，输出窗口取旧 IO 的结果读取窗口（含未改动的奇数尾部）；旧定理无输入条件，admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 FP.Config 的 native FP32 后端与全部 Tagged 载荷（含非有限字）证明完整 grid 的结果读取等价，不需要数值改写规则。
- **证明路线：** [RoundedRows.lean](RoundedRows.lean) 复用 Legacy 的实际 `Source.execution`、`Source.execution_memory` 和行内访问引理，在真正的 RoundedExt backend 上保留类型化 FP32 cast。证明 Q/K 每行的 active 写回、不同 row 不改动本行输入/系数、任意两个 row 写回交换以及完整 grid 的任意排列内存一致。`FPEquiv.lean` 再以 `of_strict_launches` 连接两侧独立序列化、实际执行及 TraceSafe，通过原候选的 IndexCSE 逐 program 等价得到完整观察输出及两侧 frame。
- **范围：** 保留完整 grid、Q/K 原地更新和未修改的奇数尾部。无新增数值条件；`legal_inputs` 给出承认整表且满足 StandardInputs/IO 的非空见证。公开结论与见证均接受 `#axiomsClean` 检查。未提供 GPU 加速计时。
