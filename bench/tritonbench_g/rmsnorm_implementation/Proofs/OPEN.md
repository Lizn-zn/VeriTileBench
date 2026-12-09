# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormImplementation.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`(p₀, p₁)` 为自由参数，两侧只启动该 program；块大小 `B` 为一般参数；IO 为现有单行 IO 中该 program 的窗口（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意步长、长度、块大小与 eps，在旧假设表下证明两份源码对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) p₀ p₁]`。
  - `candidate`: `fun _ => [launch (indexCommutedKernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) p₀ p₁]`。
- **候选源码说明（公开入口原文）：** The candidate commutes an integer index product.
- **保留的旧 headline：** `specification rmsnorm_index_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
- **具体已有引理及剩余义务：** 已核对 `FPInterface.source_runs_equal` 与 `FPSuccess.success`：旧結論只保证旧 ProfiledRewrite.engine 上的完整 typed 运行及相等内存；两次循环的 current Structural.TraceSafe、`ofAlgorithmAt` 的 masked active IO 边界和 frame 尚未补齐。候选仅交换整数地址乘积，未确认存在额外数值条件。
