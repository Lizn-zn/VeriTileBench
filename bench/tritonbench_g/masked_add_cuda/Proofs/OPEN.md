# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP

- **结论：等价。** `specification equivalence` 证明原公开选择的任意 pid。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`pid` 为自由参数，两侧只启动该 program（axis 0）；IO 为现有单 kernel IO 中该 program 的窗口（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换；输出仅在 veto 为 0 处写入），grad/data 按 FP32、veto 按有符号整数存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在选定的融合 native 图下证明两份完整源码对任意状态成功并逐单元一致（仅要求活跃 grad 输入为字叶）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (masked_add_kernel storage "grad" "data" "mask" n alpha) pid]`。
  - `candidate`: `fun _ => [.at (commuted_masked_addKernel storage "grad" "data" "mask" n alpha) pid]`。
- **候选源码说明（公开入口原文）：** The candidate adds the scaled data on the other side.
- **保留的旧 headline：** `specification masked_add_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
- **具体已有引理及剩余义务：** 旧 `KernelNativeResults.masked_add_commuted_equiv` 选定 `Graph.nativeAlgebra`，把两个表达式降级为同一 FMA，需梯度输入为 word leaf；当前 `RoundedExt.backend` 不是该固定 native graph。`Typed.execution` 构造了任意代数下原程序运行；需证明两份实际 compute 语句在当前 rounding 下的执行及相同 active 结果，补 `ofAlgorithmAt` 的精确 mask/metadata 绑定、两侧 TraceSafe、frame，不能直接复用 native FMA 同形性。


## 本轮完成

- 复用 Legacy 的 `execution`、`execution_memory`、`expected_frame` 和 `Variant.execution`，新 `candidate_memory` 使用实际 Ext.add 交换（包括非有限值）及同一舍入；不采用旧 native FMA 合并。
- `local_safe` 从公开三输入窗口推安全，公开 output mask 由 exact-cell INT32/INT64 veto 绑定推导，完整外部 frame 包括 vetoed grad cell。
- [FPEquiv.lean](FPEquiv.lean) 用 `of_one_program_on`、`rounded_good` 连到公开 Pair、`legal_inputs` 提供整表/标准域见证。保持原指定 block 范围，不是全 grid。未提供 GPU 加速计时。
