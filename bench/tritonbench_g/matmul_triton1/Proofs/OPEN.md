# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence (p) (R : Rules)` 直接证明未改变的 [公开题面](../FPEquiv.lean)，不是 Legacy headline 的重新命名。
- **范围：** 完整行主序 grid；原公开 admissible 的规范源、索引、存储界、grid 合法性及输出分离条件全部保留。两侧独立任取允许的 Serialization，覆盖所有输出、实际 TraceSafe、成功执行和外部 frame。
- **证明路线：** `RoundedModel.lean` 将旧逐 block `Core.accumulation` 映射到实际 Ext 后端，保留掩码填零、FP32 load、`allow_tf32=False` 的真实 dot 计划（含填充、tree / fused chain）与独立 FP32 加法。`RoundedSource{Prelude,Body,Full,Safety}.lean` 和 `RoundedMask{Prelude,Body,Full,Safety}.lean` 复用原 Legacy 分解、寄存器与指针不变量，直接证明两份实际计算的内存结果和安全。`FPEquiv.lean` 复用原 `Geometry.covers`、`Geometry.offset_injective`、`Geometry.stores_disjoint`，经通用 `serialization_mapped` / `schedule_writes` 将两侧独立顺序组装为完整结果与 frame；未要求新规则或数值条件。
- **非空真见证：** `RoundedWitness.lean` 的 `legal_inputs` 给出真实满足整张规则表的 `nearestExactSingle`、标准界内 exact 输入单元、合法 1×1×1 矩阵、K block=2 与完整 grid。
- **公理：** 公开结论、合法输入见证及新增执行、安全、内存不变量定理均用 `#axiomsClean`（propext、Quot.sound、Classical.choice）。旧 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 原样保留。不声称完整 IEEE 硬件实现逐位一致；未提供 GPU 加速计时。

## 原始迁移记录（历史）

> # 保留：公开 RoundedKernelPair 题目
>
> ## VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP
>
> - **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
> - **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整行主序 grid 上以任意顺序启动所有 program；IO 为输入、权重与输出矩阵；admissible 保留旧定理的规范源、索引、存储界、grid 合法性与输出分离条件。
> - **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与任意 dot 原语下证明两份完整 grid 程序等价。
> - **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
>
> ## 本轮公开接口/旧证明边界核对
>
> - **当前实际 launch：**
>   - `original`: `fun _ => [.grid (Kernel.source p) (Geometry.count (Core.geometry p))]`。
>   - `candidate`: `fun _ => [.grid (Kernel.maskHoisted p) (Geometry.count (Core.geometry p))]`。
> - **候选源码说明（公开入口原文）：** The candidate hoists the loop-invariant masks.
> - **保留的旧 headline：** `specification source_pair_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
> - **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
> - **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
>
> ## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）
>
> 核对 `Pair.equivalent` 与 `DotProfile.algebra`：旧后端使用 Word α 图节点并将 Core.Primitives.dot 注入解释。在公开 Ext backend 上还需证明实际 typed masked load、cast、dot 与最终存储的逐 block 关系，随后才能迁移原 SourceIO / MaskIO 的覆盖和 frame。公开保留几何/分离条件，暂不需改域。
