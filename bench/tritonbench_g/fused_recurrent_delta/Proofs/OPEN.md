# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRecurrentDelta.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动所选正向或反向 kernel 的同一个 program `(bh, iv)`，带运行时 scale；IO 与 RealCorrect 相同；admissible 无额外条件，与旧定理一致。旧定理里的原生指令与路由属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生字指令与给定路由下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch kind Bool.false s f scale bh iv]`。
  - `candidate`: `fun _ => [launch kind Bool.true s f scale bh iv]`。
- **候选源码说明（公开入口原文）：** The optimized candidate drops the zero key-grid output-address term.
- **保留的旧 headline：** `specification kernel_equivalent`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedSourcePair.lean](RoundedSourcePair.lean) 复用 Legacy SourcePair.executes/safe，将实际 programOf 的运行时 scale binding 和真实 pid1=0 接到当前 RoundedKernelPair.backend；两个正反向实际 invocation 的 Option 结果及安全 iff 已证明，no_strong_refutation 排除真实强输出反例。
- Legacy RuntimeCorrect.transfer 绑定 engine M 的 literal scale，而当前 public launch 使用 Exact.back 的 scale 字；仍须连接该实际绑定、真实 typed cast/归约、正反向循环成功、各写回 channel 及 frame，不能直接把旧 native routes 代替这些义务。原 scope 单 (bh,iv)，未提供 GPU 加速计时。
