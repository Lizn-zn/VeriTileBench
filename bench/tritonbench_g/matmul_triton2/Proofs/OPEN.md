# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence (p) (R : Rules)` 直接证明未改变的 [公开题面](../FPEquiv.lean)，不是旧 model 的 headline 换名。
- **范围：** 完整 grouped grid；原公开 SourceBounds、Geometry.Valid、正 K block 和输出与两个输入相离条件均保留。原公开独立 stride 全部支持；两侧独立任取允许的 Serialization，覆盖完整输出、TraceSafe、成功执行与外部 frame。
- **证明路线：** `RoundedModel.lean` 保留真实逐 block FP32 load、默认 TF32 输入转换及 MMA 树/融合链计划，再执行独立 FP32 carry 加法（区别于 matmul_triton1 的 allow_tf32=False）。`RoundedSource{Prelude,Body,Full,Safety}.lean`、`RoundedMask{Prelude,Body,Full,Safety}.lean` 使用原 Legacy 分解、grouped 索引和 loop 不变量，证明两个实际 kernels 在舍入模型的成功、安全与完整写回。`FPEquiv.lean` 复用原 geometry coverage / offset / disjoint 引理与共享 `serialization_mapped`、`schedule_writes`，组装两侧任意独立顺序。不添加规则表条目及输入域假设。
- **非空真见证：** `RoundedWitness.lean` 的 `legal_inputs` 给出 `nearestExactSingle_admitsTable`、标准界内 exact cell、合法正 block 与一 CTA 完整 grid。
- **公理：** 全部新增公开、重要执行、安全及见证定理带 `#axiomsClean`，只允许标准公理。原 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 保留；不声称硬件逐位实测，未提供 GPU 加速计时。

## 原始迁移记录（历史）

> # 保留：公开 RoundedKernelPair 题目
>
> ## VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.RoundedFP
>
> - **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
> - **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行主序 grid 上以任意顺序启动所有 program；IO 为输入、权重与输出矩阵；admissible 保留旧定理的源界、grid 合法性、内块正与输出分离条件。
> - **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与任意 dot 原语下证明两份完整 grid 程序等价。
> - **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
>
> ## 本轮公开接口/旧证明边界核对
>
> - **当前实际 launch：**
>   - `original`: `fun _ => [.grid (KernelOnly.source p) (Geometry.count (Core.geometry p))]`。
>   - `candidate`: `fun _ => [.grid (KernelOnly.maskHoisted p) (Geometry.count (Core.geometry p))]`。
> - **候选源码说明（公开入口原文）：** The candidate hoists the loop-invariant masks.
> - **保留的旧 headline：** `specification source_pair_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
> - **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
> - **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
>
> ## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）
>
> 核对 `Pair.equivalent`、`SourceRuntime.source_execution_memory` 和 `SourceIOProof.precision`，这些对 Word α 图 carrier、DotProfile.algebra 证明，且旧 symbolicPrimitives 与实际 Ext.dot 解释不是定义相等。缺实际 load/cast、默认 TF32 dot 和完整独立 row-major grid 的安全执行/readback 对应；既有 SourceBounds 不可省略。
