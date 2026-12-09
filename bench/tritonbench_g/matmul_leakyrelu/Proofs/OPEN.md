# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（并设置 num_programs）；IO 为 A、B 与输出 C；admissible 保留旧定理的 C≠A、C≠B 条件。旧定理关于 TF32/FP32 收缩的数值前提属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件对空 FP32 准入表给出反例（refutation），并在收缩规则的数值前提下给出条件等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (Whole.kernel p.request) (jobs (Whole.kernel p.request) p)]`。
  - `candidate`: `fun _ => [.ofInvocations (Whole.contractedKernel p.request) (jobs (Whole.contractedKernel p.request) p)]`。
- **候选源码说明（公开入口原文）：** The candidate accumulates the dot product into the live accumulator.
- **保留的旧 headline：** `refutation source_pair_disproved`, `specification source_pair_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧反证针对历史语义，不直接反驳当前公开 Pair。缺一个同时满足 AdmitsTable（含 MMA-ADD-ZERO）、StandardInputs、公开 admissible/IO、安全成功实际执行的共享舍入见证，且候选每个允许的 serialization 都不能复现该输出。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
