# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（并设置 num_programs）；IO 为长度 n 的带符号步长输入与输出视图；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意参数、在空规则集下证明两份源码（单 tile 与 grid-stride 两个分支）等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (sourceOf Bool.false base input output n) (jobs Bool.false base input output n)]`。
  - `candidate`: `fun _ => [.ofInvocations (sourceOf Bool.true base input output n) (jobs Bool.true base input output n)]`。
- **候选源码说明（公开入口原文）：** The candidate commutes an integer index product.
- **保留的旧 headline：** `specification index_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际迁移发现的顺序冲突

`Proofs/OrderObstruction.lean` 中 `order_obstruction` 给出 n=513、两个 CTA（block=512）、base=2、输入 stride=1、输出 stride=0、X/Y 两个分离 region 的整表模型 `exact` 实例。X 前 512 个输入为 0，第 513 个为 1；所有输入在 StandardInputs 内，满足公开 `admissible`、`InBounds`、`InputCells`。两份源码真实执行均 TraceSafe 和成功：原版顺序 [0,1] 时 Y[0]=2，候选顺序 [1,0] 时 Y[0]=1。旧 `kernel_execution` 直接接上实际 rounded source，每个 tile 的写回值由其实际执行证明，不是 GPU 实验。`#axiomsClean order_obstruction` 验证该辅助定理。此冲突说明公开的任意独立顺序一致性缺少输出写地址不冲突/相应读写分离条件；但候选也允许 [0,1]，因此此见证不满足 `RoundedKernelPair.refutes` 要求的“每一种候选顺序均不等”，不能计为公开反证。保持 OPEN，不修改公开 IO 或 admissible。
