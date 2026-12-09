# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FifthOrderSphHarmonics.RoundedFP

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence (d : Grid.Direction) (p : Parameters) (R : Rules)` 直接证明 [公开 FPEquiv.lean](../FPEquiv.lean) 中 original 与 candidate 的判断，涵盖前向、反向两个方向。
- **证明路线：** 原 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 及旧执行、安全引理全部保留。复用 `Grid.order_correct`、`IOSchedule.order_run` 和 `KernelSafety.forward/backward`，使用真实 rounded backend。通过 `SourcePair.source_exec/source_safe` 和 `schedule_congruence` 转移到实际候选；`serialization_mapped`、`RoundedKernelPair.of_strict_launches` 将各自任意排序的完整 grid 连接到统一初始输入的结果、TraceSafe 与 frame。
- **范围：** 前向和反向各自在完整 grid（Grid.blocks p 个 program）上以任意顺序启动；IO 为坐标与谐波（或梯度），保留原公开 admissible 的输出列宽条件。未修改 IO、源码和公开题面。
- **非空性与公理：** `legal_inputs` 给出每个方向的合法 StandardInputs、InBounds 和 InputCells 及承认整张规则表的 exact rounding；两个定理都附 `#axiomsClean`。
- **证据范围：** 这是公开规则集下的等价证明，不声称完整 IEEE FP32 位值测试或 GPU 优化加速；未提供 GPU 加速计时。
