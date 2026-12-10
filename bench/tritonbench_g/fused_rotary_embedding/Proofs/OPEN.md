# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整源 grid 上以任意顺序启动所有 program；IO 为 Q/K/V/cos/sin/上下文长度/块表输入与原地 Q、间接 K/V cache 输出；admissible 保留旧定理的配置合法性与元数据域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 指令与任意其余代数下证明两份完整 grid 程序等价。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) / [RoundedSafety.lean](RoundedSafety.lean) 重放真实 FP32 load 与算术、实际 Q 存储先于 leader K/V 读写的完整源码和访问安全。 [RoundedLocal.lean](RoundedLocal.lean) 将 actual typed scatter 对应 Legacy 的五组 programWrites（从实际 entry 内存经 M.fp32Load 取值）。 [RoundedSchedule.lean](RoundedSchedule.lean) 复用旧 Work/输出地址注入性、cache metadata 与写回成员关系，证明不相交的 program 只更新自身 Work、保留未执行 Work 的输入，并完整证明读回与 raw frame。复用 SourcePair 源程序共享整数 offset 等价，以 `of_strict_launches` 比较任意两种独立序列化。
- **范围：** 完整二维 head × token grid，Q 原地更新、leader K/V cache 写回、原配置/metadata 约束及原有 cache layout 均保留。无新增数值条件；`legal_inputs` 给出整表合法标准输入（context length=1、block id=0）的非空见证。公开结论及见证均接受 `#axiomsClean`。未提供 GPU 加速计时。
