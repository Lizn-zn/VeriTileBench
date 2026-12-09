# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：每个 segment 一次 launch，按 segment 顺序串行（segment 可在输出上重叠，旧调度同样按 batch 顺序），launch 内为该 segment 的全部 tile program（沿用旧 job 的 pid/numPids）；ABI 固定为旧定理要求的 FP32/FP16/FP32，三种元数据宽度与 ADD_INPUTS 保持任意；IO 为旧 IO 的六个输入，输出窗口取旧 IO 的结果读取窗口（全部输出格，含 segment 外的格）；admissible 为旧定理的元数据域与几何条件。旧 native 域中 FP16 权重字可往返的条件属于 Raw 字表示，在 rounded-real 输入下不再出现。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 native 原语与余下代数，在 FP32/FP16/FP32 ABI、私有区域、segment 适配、维度一致、容量与连续布局条件下证明完整 grid 的结果读取等价，不使用浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (kernel (abi starts lengths adapters addInputs)) p shape segments`。
  - `candidate`: `fun _ => launches (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters addInputs)) p shape segments`。
- **候选源码说明（公开入口原文）：** The candidate reuses the computed tile offsets instead of recomputing tile indices.
- **保留的旧 headline：** `specification sgmv_grid_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
