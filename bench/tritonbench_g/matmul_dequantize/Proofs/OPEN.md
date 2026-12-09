# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulDequantize.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。四对 kernel 各自在其完整 grid 上以任意顺序启动所有 program；IO 为各自的输入/打包权重/缩放/零点区域与输出；admissible 保留旧定理的 grid 合法性与输出区域分离条件（旧定理的 jobs 顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数（与任意 Dot 后端）下证明四对完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalGptq`: `fun _ => [.grid (VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.source p₁) (Geometry.count (FirstGrid.geometry p₁))]`。
  - `candidateGptq`: `fun _ => [.grid (Candidate.First.source p₁) (Geometry.count (FirstGrid.geometry p₁))]`。
  - `originalS2`: `fun _ => [.grid (FPTypedSecond.source p₂) (Geometry.count (SecondGrid.geometry p₂))]`。
  - `candidateS2`: `fun _ => [.grid (Candidate.Second.source p₂) (Geometry.count (SecondGrid.geometry p₂))]`。
  - `originalDequant32`: `fun _ => [.ofJobs (Dequant32.source p₃) ((List.range (Geometry.count (DequantGrid32.geometry p₃))).map (D32IO.invocation Exact.back p₃))]`。
  - `candidateDequant32`: `fun _ => [.ofJobs (Candidate.D32.source p₃) ((List.range (Geometry.count (DequantGrid32.geometry p₃))).map (D32IO.invocation Exact.back p₃))]`。
  - `originalDequant16`: `fun _ => [.ofJobs (VeriTile.Bench.TritonBenchG.MatmulDequantInt4.FPTyped.source p₄) ((List.range (Geometry.count (DequantGrid16.geometry p₄))).map (D16IO.invocation Exact.back p₄))]`。
  - `candidateDequant16`: `fun _ => [.ofJobs (Candidate.D16.source p₄) ((List.range (Geometry.count (DequantGrid16.geometry p₄))).map (D16IO.invocation Exact.back p₄))]`。
- **候选源码说明（公开入口原文）：** The GPTQ candidate uses scalar addresses. / The S2 candidate uses scalar addresses. / The FP32 dequantization candidate uses scalar addresses. / The FP16 dequantization candidate uses scalar addresses.
- **保留的旧 headline：** `specification gptq_scalar_address_equiv`, `specification s2_scalar_address_equiv`, `specification dequant32_scalar_address_equiv`, `specification dequant16_scalar_address_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 具体还要核对 ofJobs 丢弃旧 job.backend/arguments 的定义与真实 runtime 绑定；不得省略必要参数。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
