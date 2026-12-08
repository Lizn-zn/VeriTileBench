# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonAttentionScalarABI.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整流水线：前向、预处理、反向三次 launch 串行，各自启动整个网格（旧定理对各段 work 为网格任意排列成立，与 launch 内任意顺序一致；沿用旧 invocation 的 pid、numPids 与寄存器清空）；scale 为 sm_scale 的实数值（旧定理由标量 ABI 投影得到，作为核字面量）；IO 逐字复制旧窗口（含 L/M/NewDO/Delta 草稿区）；admissible 为旧 ZeroDQ。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意标量 ABI、存储所有者、native 指令集与字面量编码，在三段 work 都是各自网格的排列时证明物化 native 流水线等价，唯一改变是预处理行基址的精确移位算术。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
