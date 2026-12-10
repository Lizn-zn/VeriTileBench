# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence` 对 [公开原题](../FPEquiv.lean) 的两种 autotune 配置直接成立。
- **证明路线：** [Legacy](LegacyFPEquiv.lean) 保留；迁移其 prepared prefix 关系、活动写地址单射、稳定 scatter、执行安全及 frame。真实 backend 的 FP32 load 可能舍入，不用旧 `copyBackend` 的载荷恒等假设；两份真实源码选中同一输入时写回同一个实际 FP32 load 值。各自配置的所有合法 grid 排列均覆盖该选中输入，`serialization_mapped` 和 `RoundedKernelPair.of_strict_launches` 连接公开判断。
- **原范围：** 两种列出的 autotune 配置，各自完整 grid 和任意独立顺序；保留 `KernelSeparate`、输入选择 mask 与 inclusive prefix 的关系，只比较公开的有效输出前缀及 frame。未更改配置、IO 或源码。
- **非空性、公理：** `legal_inputs` 给出列出的配置、分离区域、合法 mask 和 prefix 以及 StandardInputs、InBounds、InputCells 与整表舍入；两定理附 `#axiomsClean`。
- **证据范围：** 形式化规则集下等价，而非 GPU 逐位测量或性能对比；未提供 GPU 加速计时。
