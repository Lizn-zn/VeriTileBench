# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 kernel 选择（`Stage`）：inner 与 cumulative 两个旧定理合为一个题目；每侧按宿主的全部 launch plan 依次启动，每个 plan 在 axis 0 上启动全部 lane；IO 为现有 Algorithm IO 的平铺窗口（经 `ofAlgorithmAt` 转换，区域名取源码的字面角色），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理分两条：inner 在任意数值规则集 R 下对任意 plan base 证明单 kernel 对任意状态等价；prefix 在空假设表下对任意 plan base 证明单 kernel 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => match s with | .inner c => c.plans.map (planLaunch fun base => (innerOriginal c base).kernel) | .cumulative c => c.plans.map (planLaunch fun base => (prefixOriginal c base).kernel)`。
  - `candidate`: `fun _ => match s with | .inner c => c.plans.map (planLaunch fun base => (innerSumLeft c base).kernel) | .cumulative c => c.plans.map (planLaunch fun base => (prefixIndexFirst c base).kernel)`。
- **候选源码说明（公开入口原文）：** The inner candidate adds the carry and the dot on the left; the prefix candidate multiplies its signed address index first.
- **保留的旧 headline：** `specification inner_source_equiv`, `specification prefix_source_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
