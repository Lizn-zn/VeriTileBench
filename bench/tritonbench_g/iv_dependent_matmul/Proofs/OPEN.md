# 结论：证明等价

在 [Proofs/FPEquiv.lean](FPEquiv.lean) 中的 `specification equivalence` 完成不变的 [公开入口](../FPEquiv.lean) `original g schedule ≡[R] candidate g schedule`。范围仍为 **完整 grid**、全部五种现有 pointer schedule 及任意不同的选择，使用既有原始 Layout 与 64 位 Launchable 条件；两边均使用 .accumulator（live carry 的三参数 dot），不把它等同于两参数 dot 后相加。不新增数值条件或改源码/Legacy。

- `RoundedReference` 与 `RoundedExecution` 根据 Legacy 的实际五种指针-stage invariants、循环、动态 K 边界与 `Schedules.execution_memory` 迁移到 RoundedExt 全模型。真实初值与两种加载 mask 默认值由 `Rounding.round_none_zero` 给出；实际 `.dotAcc` 使用任意 TF32 preprocessing、dot plan 和实际 live accumulator，而非旧 K8 选择；tail 保留**两个不同的、默认 slot 的** FP16 narrowing 与 FP32 store cast。
- `RoundedEntry`、`RoundedTail` 证明真实寄存器、地址和写回；`RoundedSafety` 复用 Legacy 的 generic `SourceSafety.body_safe` 等访问证明，绑定实际执行状态和每个合法 CTA。
- `RoundedGrid` 复用原 canonical owner/index、覆盖、active 地址单射、掩码和 frame。Layout 的 C≠A、C≠B 保留输入区域；每个输出由同一初始输入决定。通过任意排列的完整 grid 得出同一精确输出及 frame。 `RoundedPublic.complete` 将两侧独立序列化恢复成实际 grid，并比对无关 pointer schedule 的 recurrence。
- `RoundedWitness.legal_inputs` 给出非空 1×1×1、preLoad 与 postLoad、实际地址/布局、标准输入和全表舍入见证。各核心定理与公开 headline 经 `#axiomsClean` 验证。
- 未提供 GPU 加速计时；不是 GPU 逐位或性能实验。
