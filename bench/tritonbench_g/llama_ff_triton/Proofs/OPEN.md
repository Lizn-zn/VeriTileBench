# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LlamaFFScalarCast.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动 Grid.count p 个 program（沿用旧 job 的 pid 与 setPids）；IO 由旧 ArrayProgramIO 经新适配器 ofArray 得到：每个输入数组限制在旧 IO 的有限读足迹上（与输入值无关），FP16 视图与 int8 字节视图在同一缓冲区上保留为两个通道，输出为整个 FP16 输出张量；admissible 为旧 byteDomain 限制到被读取的字节。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意标量/K16 原语模型与全部可接受 half/int8 载荷证明完整 grid 等价，只交换有符号整数输出下标乘法，不使用浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
