# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [新证明](FPEquiv.lean) 的 `specification equivalence` 证明 [公开题面](../FPEquiv.lean) 的 unit-column-stride 候选与原完整程序等价。
- **证明路线：** [Legacy](LegacyFPEquiv.lean) 保留。使用真实 rounded backend 直接复用旧 `KernelGrid.single`、`GridExecution.compose`、`UnitStrideEquivalence` 的执行和访问安全。恢复两侧任意独立的完整二维 grid 排列；利用每块活动地址、全覆盖、原有分离/单位列步长及输出单射证明实际写回与 frame，不引入数值改写。
- **原范围：** FP16 和 FP32 两种 profile，原有 `KernelGrid.Valid` 所有条件保持不变，原始 packed INT32 权重/零及对应 scale 的 IO 不变。
- **非空性、公理：** `legal_inputs` 为两个 profile 构造承认整表的舍入及合法输入、bounds/cells；两定理均以 `#axiomsClean` 核对标准基底。
- **证据范围：** 公开规则集下的等价，不声称 GPU 逐位实测或性能结论；未提供 GPU 加速计时。
