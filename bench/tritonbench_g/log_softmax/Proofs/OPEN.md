# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [新证明](FPEquiv.lean) 的 `specification equivalence` 涵盖 [公开原题](../FPEquiv.lean) 的前向与反向两个方向。
- **证明路线：** [Legacy](LegacyFPEquiv.lean) 保留。复用原 Kernel/Rewrite/KernelGrid 的有符号索引重写、安全、scatter 和坐标单射；迁移为实际 rounded backend，按源程序保留 FP32 load/cast、实际 reduction layout、两次 backward cast 和其他操作。证明每个活动写入事件的 key 唯一，写回值只依赖初始只读 input/gradient；对于任意独立的 grid 顺序，存在相同的 scatter 记忆结果（包括从未写过的单元）及 frame。通过 `serialization_mapped`、`RoundedKernelPair.of_strict_launches` 连接公开判断。
- **范围：** 两个方向均覆盖实际完整 grid，保留 forward 的 C>0 条件；没有增加 BM>0 或 N≤C 的条件，空 grid 和部分被 mask 的输出单元按原公开执行判断处理。
- **非空性及公理：** `legal_inputs` 为两个方向构造整表舍入与公开合法输入，含 StandardInputs、InBounds、InputCells；两定理通过 `#axiomsClean`。
- **证据范围：** 形式化规则集下等价，不宣称 GPU 逐位测试或性能结果；未提供 GPU 加速计时。
