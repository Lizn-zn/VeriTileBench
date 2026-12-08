# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动全部 program（旧定理对 work 的任意排列成立，与 launch 内任意顺序一致；沿用旧 invocation 的 pid、numPids 与寄存器清空）；旧 ArrayProgramIO 的读足迹依赖元数据（稀疏 gather），所以用新适配器 ofArrayUpTo：每个数组按容量 caps 取整段，caps 为题目参数，admissible 要求旧 IO 从元数据算出的全部读偏移落在容量内（旧 InBounds 对足迹的要求），再加旧序列长度域与 Separated/Contiguous/0<BM/0<BN；输出窗口为旧 IO 的 address/active。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意运行时与比较指令集，在分离、连续布局、正块大小与 work 为全部 program 的排列时证明完整 grid 等价，唯一改变是融合 FP32 零块赋值与其后的掩码选择。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
