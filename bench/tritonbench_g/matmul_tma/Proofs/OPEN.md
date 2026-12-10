# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧各启动唯一的 program（pid 0）；IO 为 FP16 的 A、B 块与按选定精度输出的 C 块；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生指令集、任意剩余代数与任一 profile 下证明两份单 program 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (source (params h f) f.half) 0]`。
  - `candidate`: `fun _ => [.at (kernelDirectOutput h f) 0]`。
- **候选源码说明（公开入口原文）：** The candidate stores the output directly, without the explicit conversion.
- **保留的旧 headline：** `specification kernel_equivalent`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedMemory.lean](RoundedMemory.lean) 将两侧实际 FP16 typed dot 连接到当前 MMA 计划，并得到完整实际执行与各自写回公式。FP16 原版先在未标记 slot 做显式 FP32→FP16 转换，再做隐式 typed store；候选把转换内联到 store，其显式转换实际带 some .fp32 tag，隐式 store 仍为 none。旧 native 模型把两种转换上下文解释成同一个指令，不能替代新规则。
- [RoundedConditional.lean](RoundedConditional.lean) 的 fp32_equivalence 已证明整个原公开 Pair（限制 f.half=false）；conditional_pair 在 f.half=false 或对任意 Ext 都有 FP16 tagged/untagged apply 相等时，给出完整原 IO 安全、成功、frame 及任意 serialization 观察一致。未在公开声明新增该条件，也未发现符合整表的强反例；仍 OPEN。未提供 GPU 加速计时。
