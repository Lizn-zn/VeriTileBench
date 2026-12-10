# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 `specification equivalence` 直接证明完整公开命题。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 M 个行 program（沿用旧 native IO 的 program id 与 numPids）；IO 为旧 native IO 的九个输入与七个输出窗口及其掩码；admissible 为旧定理的宽度检查、读写分离与 native 几何条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数与比较实现，在宽度、读写分离与几何条件下证明完整普通 grid 的执行等价。
- **证明范围：** 原及候选全部 M 行，宽度检查、读写分离与原公开 NativeGeometry 不变；覆盖启用或禁用的全部归一化、残差、dropout、第二流及 affine flags。包括 N=0 的统计量与 M=0 的空 grid。无新增数值条件。

## 迁移前公开接口/旧证明边界核对（历史缺口，以下已关闭）

- **当前实际 launch：**
  - `original`: `fun _ => [launch (quoted f r stride M N eps p) M]`。
  - `candidate`: `fun _ => [launch (Pair.indexCommuted f r stride M N eps p).kernel M]`。
- **候选源码说明（公开入口原文）：** The candidate commutes X's initial row/stride product.
- **保留的旧 headline：** `specification index_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 迁移前的 Legacy/bridge 缺口（历史）

复核 `GridPair.equivalent`，其 `transport_run` 移植 OrdinaryRun 并使用同一个独立 row merge；当前公开语义则让 CTA 依次读取实际更新内存，且双方顺序独立。还要把原 TypedSource.Comparisons、Philox、所有 dtype 和可选写回实例化到真实 Ext backend，利用公开 ReadWriteSeparated/Geometry 证明 sequential composition 及原始 frame。

## 已验证的完整迁移

- `RoundedPhases.lean` 证明实际后端六个源码阶段的执行匹配。首遍、两个 dropout/scale 流、residual 和 normalization 直接连接旧 typed source；affine 的原始 untagged 数值运算必须走实际 default precision slot，独立的 adapter 与 `affine_run` 证明只在该阶段使用，不把其他明确 FP32 算术替换为 untagged 运算。保留真实源代码、Philox、cast、归约及任意计划。
- `RoundedAffine.lean` 复用原读回推导，使用归一化阶段实际寄存器 mean/rstd，而不是用 affine adapter 重算统计量。 `RoundedRow.lean` 证明真实完整单行返回、实际 typed output cells 与 frame； `RoundedRowReads.lean` 证明所有写入值仅依赖初始 input regions，复用 Legacy 的输入域与列范围。
- `RoundedSafety*.lean` 在真实 rounded 后端逐阶段证明访问安全； `RoundedSafety.lean` 组合全部阶段。候选的 actual source equality 和安全性沿用 Legacy 的 `Pair.execution` 与 `Pair.trace_safe`，未采用旧默认精度解析器替代真实执行。
- `FPEquiv.lean` 使用 `schedule_writes` 及原 `NativeGeometry.written_row_unique`，证明两侧**任意独立**完整 grid 序列均成功、安全、输出一致且未写单元保持初值。没有使用仅同序或旧 independent-row merge 代替实际 serial execution。
- `RoundedWitness.lean` 的 `legal_inputs` 是一个 M=N=1 的合法实际完整 grid、整表舍入见证，输入在标准界内、精确 cell 绑定，并且公开 bounds/admissible 成立。
- 所有新增结论使用 `#axiomsClean`；仅允许 propext、Quot.sound、Classical.choice。公开入口、Legacy、原始源码、规则与 real correctness 保持不变。候选未提供 GPU 加速计时；此处不声称更快。
