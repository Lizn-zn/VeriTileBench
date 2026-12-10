# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（清空寄存器并设置 num_programs），并传入运行时 sm_scale；IO 为 Q、K、V 与输出 O、L；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意布局证明两份完整 grid 程序等价（含全部原始标量 ABI）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (ActualSource.kernel (parameters x)) (jobs (ActualSource.kernel (parameters x)) x scale)]`。
  - `candidate`: `fun _ => [.ofInvocations (ActualSource.indexCommuted (parameters x)) (jobs (ActualSource.indexCommuted (parameters x)) x scale)]`。
- **候选源码说明（公开入口原文）：** The candidate normalizes the integer head offsets.
- **保留的旧 headline：** `specification whole_fp`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy / bridge 迁移（仍 OPEN）

- [RoundedOrdering.lean](RoundedOrdering.lean) 的 `same_source` 将 Legacy `IndexPair.runs/safe` 原样实例化为任意实际后端、真实 source，`no_strong_refutation` 证明任何原排序都存在相同 candidate 排序，输出不可能对所有候选排序都不同；运行时 scale 参数保留。
- [RoundedOwnership.lean](RoundedOwnership.lean) 的 `legitimate_overlap` 给出 B=H=1, N=129, D=16、因果、输出 row stride=0 的完整合法输入/配置（整表 Rounding、StandardInputs、InBounds 及 InputCells），两不同 CTA 的活跃输出共享一个地址，因此公开题面不能推出 Legacy `OutputInjective`。
- Legacy `PublicIO.grid_output_tensor` 是固定列举顺序的 last-writer 解释；`output_writer_unique` 需要上述注入性。尚不能保证独立任意排序的 readback 相同；也未声称此见证的两个顺序数值不同。公开题面不得追加条件，保留 OPEN。无 GPU 加速计时。
