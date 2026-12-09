# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatrixVectorMultip.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行块 grid（⌈N/BN⌉ 个 program，含 N=0 的空 grid）上以任意顺序启动；IO 为矩阵、向量与 N 个输出；admissible 保留旧定理的源界与 BN、BM 为正条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意原生标量与图下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.grid (Kernels.source N M BN BM) ((N + BN - 1) / BN)]`。
  - `candidate`: `fun _ => [.grid (Kernels.explicitFMA N M BN BM) ((N + BN - 1) / BN)]`。
- **候选源码说明（公开入口原文）：** The candidate writes the multiply-add as an explicit FMA.
- **保留的旧 headline：** `specification grid_explicit_fma_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 候选显式 FMA，需要把实际分开乘加和 fused primitive 的 precision、有限中间操作数及规则表 FMA-CONTRACT 的适用 guard 对齐，再证明所有 launch 顺序的执行结果；旧 native 指令模型不可直接当成当前舍入模型。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
