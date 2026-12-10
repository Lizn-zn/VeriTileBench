# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonAttentionScalarABI.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整流水线：前向、预处理、反向三次 launch 串行，各自启动整个网格（旧定理对各段 work 为网格任意排列成立，与 launch 内任意顺序一致；沿用旧 invocation 的 pid、numPids 与寄存器清空）；scale 为 sm_scale 的实数值（旧定理由标量 ABI 投影得到，作为核字面量）；IO 逐字复制旧窗口（含 L/M/NewDO/Delta 草稿区）；admissible 为旧 ZeroDQ。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意标量 ABI、存储所有者、native 指令集与字面量编码，在三段 work 都是各自网格的排列时证明物化 native 流水线等价，唯一改变是预处理行基址的精确移位算术。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [stage (Native.kernelFor c scale .forward) c .forward, stage (Native.kernelFor c scale .preprocess) c .preprocess, stage (Native.kernelFor c scale .backward) c .backward]`。
  - `candidate`: `fun _ => [stage (forwardKernel c scale) c .forward, stage (CandidateSource.preprocessKernel c) c .preprocess, stage (backwardKernel c scale) c .backward]`。
- **候选源码说明（公开入口原文）：** The candidate computes the fixed-128 preprocess row base exactly by a shift.
- **保留的旧 headline：** `specification grid_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 本轮实际三阶段序列连接（仍 OPEN）

- [RoundedSameOrder.lean](RoundedSameOrder.lean) 复用 `Pair.kernel_run/kernel_safe` 的真实固定-128 shift；forward/backward 实际源码逐字相同。任意公开原序列可按各 stage 的同一 program 顺序构造候选序列（`serial_match`）。
- `schedule_same` 在真正 rounded backend 下形式化证明完整三阶段同序成功/失败及 ScheduleSafe 相等，而非仅比较旧物化 observer；`no_strong_refutation` 排除当前强反证形状，因为候选可以重现原序列。
- 尚需从 `Grid.execute` / `Grid.forwardStep`、`preprocessStep`、`backwardStep` 与 `SourceAccess` 的 totalized typed-dot Primitives、fresh entry/undef 连接到当前实际 rounded backend，之后证明全部独立 serialization、DQ 初始绑定、scratch 和 frame。不能把新同序结果或 Legacy materialized owner graph 作为公开独立顺序等价。未新增公开条件。
