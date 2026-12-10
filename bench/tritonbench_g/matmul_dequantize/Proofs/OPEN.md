# 已证：公开 RoundedKernelPair 题目

- **结论：四个公开子题均等价。** [证明](FPEquiv.lean) 的 `specification equivalenceGptq`、`equivalenceS2`、`equivalenceDequant32`、`equivalenceDequant16` 直接针对 [公开题面](../FPEquiv.lean) 的 GPTQ、S2、FP32 affine dequant、FP16 affine dequant。
- **证明路线：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 保留。GPTQ/S2 的旧 typed dot adapter 必须与实际 rounded backend 整体相同；`first_backend`、`second_backend` 构造真实 FP16×FP16→FP32 dot 端口并证明这一相等，不忽略 dot options、precision 或计划。复用四个 `expression_implements` 以及 `ScalarAddress` 的真实候选执行、安全引理，在两侧独立任意顺序下得到同一表达式、输出与完整 frame。两轴 dequant 用共享 `serialization_mapped_injective_on` 只在合法 grid 内恢复 PID 排列，不要求非法 PID 区域存在全局逆函数。
- **范围：** 保留原四个公开的完整 grid 和原 Geometry.Valid/输出分离约束、实际逐类型 load/cast、packed INT32、FP16/FP32 及原始候选；未增加规则或数值条件。
- **非空性、公理：** 对四个方向各有 `legal_inputs*`，构造承认整表且满足 StandardInputs、真实 IO bounds/cells 的合法实例。所有四个结论及四个见证均附 `#axiomsClean`。
- **证据范围：** 规则集下形式化等价，并非 GPU 逐位测量或加速结论；未提供 GPU 加速计时。
