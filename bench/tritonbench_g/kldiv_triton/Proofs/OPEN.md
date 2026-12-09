# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalenceForward`、`specification equivalenceBackward` 证明 [公开题面](../FPEquiv.lean) 的两个实际完整 grid 比较。
- **证明路线：** [Legacy](LegacyFPEquiv.lean) 保留。用真实 rounded algebra 和其实际 Ext.eq 比较实例化旧 `Tile.Model`，直接复用 `PublicIO.forward/backward` 的独立输入公式、完整 IO frame、地址安全、所有行及归约实际执行。通过 `ProgramPair.schedule_run/schedule_safe` 以及 `SourcePair` 原有整数索引交换不变量迁移真实候选。通用 launch bridge 对两侧独立行排列证明同一公开输出。
- **原范围：** 前、反向全部原题 stride、正 block、输出地址单射约束，保留实际前向零目标与尾部 guard、原始 signed 索引及精度；无新数值/输入条件。
- **非空性、公理：** `legal_inputs` 为两个方向构造承认整张规则表的舍入与合法 StandardInputs/IO；三条定理均附 `#axiomsClean`。
- **证据范围：** 这是规则集下的等价证明，不声称 GPU 逐位或性能实测；未提供 GPU 加速计时。
