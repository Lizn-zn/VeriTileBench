# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 (batch, row) program；区域名取公开 IO 的 "x"/"weights"/"out"，步长、宽度与 eps 取自几何 `g`，块大小 `B` 为一般参数；IO 为现有整 grid IO（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换，窗口不依赖 program id），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意区域、步长、宽度、块大小与 eps 证明两份完整源码对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (source Bool.false g B) g]`。
  - `candidate`: `fun _ => [launch (source Bool.true g B) g]`。
- **候选源码说明（公开入口原文）：** The candidate commutes a natural row-address product.
- **保留的旧 headline：** `specification source_candidate_equivalence`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

核对 `RmsIO.source_safe`、`RmsIO.schedule_safe`、`RmsIO.grid_run`，旧完整 IO 安全/执行明确依赖 `OutputUnique g.parameters`，且使用固定 blockSize。公开 admissible=True、B 任意；任意 strided geometry 可以有重叠输出，未证明合法序列化间写回相容，不能直接应用旧完整 grid 定理。需要在原域内处理重叠与 B 的覆盖，不可擅加 injectivity 或固定 B。未建立强反证。
