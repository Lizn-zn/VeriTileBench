# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP

- **结论：等价。** 已在 Proofs/FPEquiv.lean 注册公开 `specification equivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`，覆盖两种存储模式、全部激活/bias/保存输出分支与完整的降序 K 循环；IO 为该 program 的输入、权重、可选 bias 瓦片及输出与可选保存瓦片；admissible 保留旧定理的块大小、规范步长与输出分离条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数与 dot 后端证明两份单 program 调用等价。
- **原迁移缺口（已闭合）：** 需把旧证明迁移到实际 rounded-real 模型，见下文新证明。

## 原迁移计划与公开接口（历史，现已完成）

- **当前实际 launch：**
  - `original`: `fun _ => [launch (source mode p) pid]`。
  - `candidate`: `fun _ => [launch (CandidateSource.source mode p) pid]`。
- **候选源码说明（公开入口原文）：** The candidate uses integer shift strength reduction at GROUP_M=8.
- **保留的旧 headline：** `specification kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **迁移前义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **迁移前验收状态（历史）：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 公开结论：两模式、所有分支和完整 K-loop 等价

- [RoundedOperands.lean](RoundedOperands.lean) 复用 Legacy `KernelPrefix.Offsets/Ready`、`KernelLoop` 分解。真实 FP32/FP16 typed dot 的缺省选项确实成功，`dot_fp32/dot_fp16` 直接对应任意公开 accumulation plans；没有总化实际失败的 dot。唯一 operand-padding tag 差异由 `zero_cast` 证明（两个 slot 对零均精确），不需要任意浮点 cast 的 tag 等式。
- [RoundedLoopTail.lean](RoundedLoopTail.lean) 沿用原 signed range（完整 K 循环）归纳、所有 bias/save 和激活分支。实际 store cast 的 precision 为 `none`；`actualOutputCell/actualScatter` 保留该 slot，**不**把旧 FP32-default store 公式当成实际执行。 [RoundedMemory.lean](RoundedMemory.lean) 证明完整成功执行与 raw-frame。
- [RoundedSafety.lean](RoundedSafety.lean) 重放每个实际 prefix、K-loop、保存、激活和输出 store 的 TraceSafe。复用 `LinearIO.access_bounds`、`LinearIO.frame` 及 `Pair.kernel_run/safe`（后者本来就适用任意 Algebra），在 [FPEquiv.lean](FPEquiv.lean) 直接连接公开 pids、两侧唯一 serialization、所有输出 cell 和外部 frame。没有将 INPUT/OUTPUT alias 排除于公开域，也没有添加数值规则/条件。
- `legal_inputs` 提供含 bias、saved output、GROUP_M=8 的非空整表合法 StandardInputs 见证。公开及关键辅助结果均有 `#axiomsClean`。
- 范围仍是指定 pid 的完整单 program，覆盖两种存储模式与所有激活/保存分支；不声明完整 host grid。未提供 GPU 加速计时。
