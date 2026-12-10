# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pid 为自由参数，两侧只启动该 pid 的一个 program（与旧 IO 一致）；IO 为该 program 的 FP32 输入行与输出行；旧定理的有限进位域是 ADD-COMMUTE 规则的适用条件，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在带守卫域模型的代数下、空经验规则集中证明两份单 program 源码在有限进位域上等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T cfg.block) pid]`。
  - `candidate`: `fun _ => [.at (chunk_global_cumsum_scalar_kernel_sum_leftKernel .fp32 .fp32 input output T cfg.block) pid]`。
- **候选源码说明（公开入口原文）：** The candidate adds the chunk sum on the left of the carry.
- **保留的旧 headline：** `specification memory_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
