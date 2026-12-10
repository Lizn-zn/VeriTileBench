# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP

- **结论：等价。** 已在本题 Proofs/FPEquiv.lean 声明公开 `specification equivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`program` 为自由参数，两侧只启动该 program；IO 为现有 Algorithm IO 中该 program 的窗口（经 `ofAlgorithmAt` 转换），浮点通道按调用的输入/输出 dtype 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意调用与配置证明两份单 program 源码对任意状态等价。
- **原迁移缺口（已闭合）：** 原要求是在每个承认规则表的舍入下给出安全执行、输出一致和完整 frame；见下文新证明。

## 原迁移计划与公开接口（历史，现已完成）

- **当前实际 launch：**
  - `original`: `fun _ => [.ofAlgorithm (Kernels.chunk_global_reversed_cumsum_vector_kernel h c) [Interface.launch program]]`。
  - `candidate`: `fun _ => [.ofAlgorithm (Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel h c) [Interface.launch program]]`。
- **候选源码说明（公开入口原文）：** The candidate writes the triangular comparison with its sides exchanged.
- **保留的旧 headline：** `specification reversed_cumsum_compare_right_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **迁移前义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **迁移前验收状态（历史）：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 公开结论：等价

- **`specification equivalence`** 仍覆盖公开任意所选 row/feature program、任意配置及规则 R。复用 Legacy `Rewrite.whole_state` 比较两边实际 rounded backend 的最终完整状态，不改变真实比较、mask、运算和 dot plans。
- `RoundedStep` 显式展开真实每次 signed scan 的 load、dot、carry sum 和 store；`RoundedSafety` 从公开几何窗口导出每一步访问安全；`RoundedLoop` 归纳所有反向时间块（含空范围），证明实际成功和完整 frame，且无布局分离假设。
- [FPEquiv.lean](FPEquiv.lean) 证明选定二维 pid 的唯一 serialization，使用 `Interface.lane` 将公开输入输出窗口准确连接到每次真实访问；完整输出 raw cell 与 frame 一致。`legal_inputs` 给出整表合法非空输入。公开定理和关键辅助定理附 `#axiomsClean`。
- 范围仍是指定 row/feature program，不声称完整 host grid，也未提供 GPU 加速计时。
