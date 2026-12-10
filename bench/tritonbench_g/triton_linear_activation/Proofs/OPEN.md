# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`，覆盖两种存储模式、全部激活/bias/保存输出分支与完整的降序 K 循环；IO 为该 program 的输入、权重、可选 bias 瓦片及输出与可选保存瓦片；admissible 保留旧定理的块大小、规范步长与输出分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数与 dot 后端证明两份单 program 调用等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (source mode p) pid]`。
  - `candidate`: `fun _ => [launch (CandidateSource.source mode p) pid]`。
- **候选源码说明（公开入口原文）：** The candidate uses integer shift strength reduction at GROUP_M=8.
- **保留的旧 headline：** `specification kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 实际舍入迁移的部分证明（仍 OPEN）

- `RoundedSameOrder.no_strong_refutation` 直接复用 Legacy `Pair.kernel_run`（可用于任意 Algebra）在真实 rounded backend 和同一公开 launch 上证明整个运行结果不能成为强反例。同时 `Pair.kernel_safe` 已给出两边实际安全判断等同。
- 试迁移 Legacy `Pair.equivalent` 时，其 `KernelValues.engine` 同时 totalize dotTyped 和补齐缺省 FP32 precision；其 `KernelMemory.outputs` 与 `LinearIO.schedule_safe` 使用该替代后端而不是实际 `RoundedKernelPair.backend`。仍缺对完整 prefix、降序 K loop（实际 dot options/casts 和 untagged slots）、激活以及全部带类型写回进行 backend 连接和安全/frame 证明。源级等同性不自动证明两边成功、安全或 frame。
- 上述辅助定理有 `#axiomsClean`，没有修改原题或新增数值规则，没有 GPU 加速计时；仍不注册公开 headline。
