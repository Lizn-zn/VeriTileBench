# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsMatmulRbeScalarDomain.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两条，对应旧两条定理（直接 Q/K/V 程序、逐字三调用 Python 父程序）：任意 program 顺序 order，每个 program 单独一次 launch 并按 order 串行（旧调度即按 order 顺序执行；输出可别名，顺序可观测），带运行时 EPS/THETA 参数与寄存器清空；IO 由 ofArray 从旧 ArrayProgramIO 得到：九个输入数组限制在旧有限读足迹上，三个 FP16/E5 输出只比较每个格子的最后写者；admissible 为旧 InputDomain（被读取的 INT8 字节）与旧定理的 even/apart 条件。旧定理的 ZeroLaws 是对算术模型的代数假设，属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 rms_qkv_index_commuted_equiv 与 pasted_qkv_index_commuted_equiv，对满足 ZeroLaws 的任意算术模型、两种权重格式与任意启动顺序证明等价，不改变浮点运算。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
