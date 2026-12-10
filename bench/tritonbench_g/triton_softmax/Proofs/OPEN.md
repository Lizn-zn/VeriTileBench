# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP

- **结论：等价。** 公开题面全部参数已由 `specification equivalence` 证明。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：p 为自由参数，两侧只启动第 p 行的一个 program（设置 num_programs，与旧 IO 一致）；IO 与旧 nativeIO 的通道、窗口与掩码相同；admissible 保留旧定理的形状一致、输出视图单射、0<B、cols≤B 与 p<rows 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在固定四 warp 原生图模型与空规则集下证明两份单行完整 FP32 调用等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => KernelLaunch.each [job (sourceOf Bool.false x y B) x p]`。
  - `candidate`: `fun _ => KernelLaunch.each [job (sourceOf Bool.true x y B) x p]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer input-row multiplication.
- **保留的旧 headline：** `specification kernel_native`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 KernelLaunch.each 保留逐次 launch 顺序；须逐项验证 programOf 生成的真实 invocation（特别是 arguments、setPids、numPids）与旧 schedule 的对应。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 本轮完成

- 复用 Legacy `StructuralAccess.source_safe` / `candidate_safe`；新 `actual_same` 直接迁移真实 signed row-index 交换，`actual_runs` / `actual_frame` 证明任意 Structural.Algebra 的实际序列成功、全外部 frame；不将原固定 warp 的 native 图或默认精度 backend 当成当前舍入模型。
- [RoundedExecution.lean](RoundedExecution.lean) 为实际源码引理， [FPEquiv.lean](FPEquiv.lean) 使用 `RoundedKernelPair.of_one_program`，原 IO / pid / 输出 / frame、整表和标准域 `legal_inputs` 不变。无新规则或数值条件。
- 原题范围仍为单个指定 program，不是全 grid；未提供 GPU 性能计时。
