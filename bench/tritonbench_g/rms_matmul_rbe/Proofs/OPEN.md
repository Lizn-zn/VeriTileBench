# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsMatmulRbeScalarDomain.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两条，对应旧两条定理（直接 Q/K/V 程序、逐字三调用 Python 父程序）：任意 program 顺序 order，每个 program 单独一次 launch 并按 order 串行（旧调度即按 order 顺序执行；输出可别名，顺序可观测），带运行时 EPS/THETA 参数与寄存器清空；IO 由 ofArray 从旧 ArrayProgramIO 得到：九个输入数组限制在旧有限读足迹上，三个 FP16/E5 输出只比较每个格子的最后写者；admissible 为旧 InputDomain（被读取的 INT8 字节）与旧定理的 even/apart 条件。旧定理的 ZeroLaws 是对算术模型的代数假设，属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件含 rms_qkv_index_commuted_equiv 与 pasted_qkv_index_commuted_equiv，对满足 ZeroLaws 的任意算术模型、两种权重格式与任意启动顺序证明等价，不改变浮点运算。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (fused p (qkvCode Bool.false fp8 p)) epsilon theta order`。
  - `candidate`: `fun _ => launches (fused p (Pair.code fp8 p)) epsilon theta order`。
  - `originalPasted`: `fun _ => launches (Pasted.pastedQKV Bool.false fp8 c) epsilon theta order`。
  - `candidatePasted`: `fun _ => launches (Pasted.pastedQKV Bool.true fp8 c) epsilon theta order`。
- **候选源码说明（公开入口原文）：** The candidate commutes the output row-index multiplication. / The parent calling the index-commuted kernel.
- **保留的旧 headline：** `specification rms_qkv_index_commuted_equiv`, `specification pasted_qkv_index_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本轮实际调度迁移：两个 Q/K/V 题仍 OPEN

`RoundedMigrationGap.lean` 的 `fixed_serialization` 证明每个程序独立一次 launch 的公开顺序唯一，保留 EPS/THETA 参数和 register clearing；没有额外任意 program 重排义务。`actual_fused` 与 `actual_pasted` 直接复用 `Pair.qkv_run/qkv_safe`、`Pasted.original_body/candidate_body`，在任意实际 Algebra 下对所有允许的序列化给出完整 state 的执行等式（含 failure）及 safety 等价。`no_strong_refutation` 与 `no_strong_refutation_pasted` 排除了两题按现有 `Pair.Inequivalent` 的强反证：候选可复现每个成功原版的完整状态。

剩余的是两边 **实际 rounded 运行必须安全成功且满足整个 frame**，而不是候选整数乘法改写的数值问题。尝试接上旧 `IOResults.implements` 时，旧 `Arithmetic.model` 的 `fp32Load := id`、同 dtype cast 直接返回输入、无 precision slot 的 scalar ports 和固定 K8 chain、无 zero 叶的 K64 reduction 与当前实际 `algebraOf` 的 typed load/cast 和 `Plans` 并不构成同一 backend。特别是 `padded_reduction_no_legacy_plan` 形式化证明公开合法 withSeed 64 树无法以旧 reduction 的输入叶证书逐叶匹配。旧安全/执行归纳还依赖上述模型的 `ZeroLaws`，不能把它直接作为公开 rounded 实现；需要重新建立实际 backend 的逐阶段 IO/成功/frame 或对具体源的独立计算值无关式迁移。这是精确的迁移缺口，不是声称不等价或数学不可证。未更改两条公开命题，不添加数值条件或规则。所有这批辅助结果经 `#axiomsClean`。无 GPU 加速计时。
