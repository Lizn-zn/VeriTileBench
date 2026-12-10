# 证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 specification equivalence 直接证明原公开判断。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`row` 为自由参数，两侧只启动该行 program；IO 为现有 Algorithm IO 中该行的跨步窗口（经 `ofAlgorithmAt` 转换），浮点通道按调用的输入/输出 dtype 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意调用与配置证明两份单 program 源码对任意状态等价。
- **证明路线：** 复用 Legacy Rewrite.whole_state 和实际整数 pointer_step，RoundedStep 直接执行真实带类型的 load/store、任意 sum 与 scan plan 的循环 body。RoundedSafety 证明活跃 index 的 signed 地址精确等于原 stride 窗口；RoundedLoop 对逐个反向 signed range 归纳得到成功、安全及 frame，对合法 c.BT=0 的空循环亦成立。没有使用旧 outputLayout 的 disjoint/injective 条件，也没有将真实 scan 改成理想求和。公开 IO 完整选定行的 typed cells 两侧相同。
- **范围：** 仍仅对原选定 row program、任意公开 c 和 stride，不是独立完整 grid。
- legal_inputs 提供满足整表与 StandardInputs、公开合法输入的实际见证；所有结论经 #axiomsClean。未提供 GPU 加速计时，规则语义等价不表示无条件 IEEE 逐位相同或运行更快。
