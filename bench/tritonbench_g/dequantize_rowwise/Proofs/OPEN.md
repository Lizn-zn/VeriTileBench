# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`pid` 为自由参数，两侧只启动该 program（axis 0）；IO 为现有单 kernel IO 中该 program 的窗口（经 `toU`、`ukernelWindows` 与 `ofAlgorithmAt` 转换），INT8 输入按整数、scale 按 FP32、输出按 FP16 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下证明两份完整源码对任意状态成功并逐单元一致。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (kernel p) pid]`。
  - `candidate`: `fun _ => [.at (indexCommutedKernel p) pid]`。
- **候选源码说明（公开入口原文）：** The candidate commutes an integer index product.
- **保留的旧 headline：** `specification selected_equivalent`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
- **具体已有引理及剩余义务：** 已核对 `FPExecution.execution`、`FPExecution.same_run`：它们对任意原始 Structural.Algebra 证明实际源执行成功及精确整数索引交换（无需 ProfiledRewrite.engine）。余下 IO 安全及 frame：`KernelCorrectness.traceSafe` 是 BlockState 语义而非该 typed Structural.TraceSafe；需连接具体 `.at` pid、masked FP32 scale 和 INT8 行读、FP16 store、外部 frame。
