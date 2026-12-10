# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动 grid `g` 的全部 program（旧定理的任意 job 列表由完整 grid 代替）；IO 为公开 Algorithm IO（六个输入区域按 `extent` 整段读取，输出地址依赖元数据值），经 `ofAlgorithmAt` 转换，Q/K/V 按 FP32、元数据按有符号整数存储；admissible 为旧定理的 0 < BN。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数、dot 支持、scale 与任意 job 列表，在 0 < BN 下证明 native 数组 IO 上的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (kernel p r .fp32 scale) g]`。
  - `candidate`: `fun _ => [launch (blockEndFactoredFP32 p r scale) g]`。
- **候选源码说明（公开入口原文）：** The candidate factors the key-block end bound.
- **保留的旧 headline：** `specification block_end_factored_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

复核 PairEquivalence 的同一 jobs 列表比较；公开只有 BN>0。需要证明各 CTA 对实际 Q/K/V/metadata 的读取在其他 CTA 写回后保持，且输出写回相容，再连接实际 backend/dot。缺独立顺序不干扰事实，不能直接用同序旧定理。
