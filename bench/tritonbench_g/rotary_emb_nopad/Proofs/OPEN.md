# 已证：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP

- **结论：等价。** 已在本题 Proofs/FPEquiv.lean 声明公开 `specification equivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：cached 选择无缓存或带缓存版本，(pid0, pid1) 为自由参数，两侧只启动该 program（与旧 IO 一致）；IO 与 RotationIO 的 uMemory / cMemory 相同；admissible 保留旧定理的 heads>0（无缓存）或 token 在范围内且元数据非负（带缓存）条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在原生节点代数与指令模型、空规则集下分别证明无缓存与带缓存两对单 program 源码等价。
- **原迁移缺口（已闭合）：** 原要求是在每个承认规则表的舍入下给出安全执行、输出一致和完整 frame；见下文新证明。

## 原迁移计划与公开接口（历史，现已完成）

- **当前实际 launch：**
  - `original`: `fun _ => KernelLaunch.each [job (sourceOf cached Bool.false g) pid0 pid1]`。
  - `candidate`: `fun _ => KernelLaunch.each [job (sourceOf cached Bool.true g) pid0 pid1]`。
- **候选源码说明（公开入口原文）：** The candidate shares the integer Q-address subexpressions.
- **保留的旧 headline：** `specification uncached_source_candidate_equivalence`, `specification cached_source_candidate_equivalence`。它们的类型/前提见原 Legacy 文件，未改变。
- **迁移前义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 KernelLaunch.each 保留逐次 launch 顺序；须逐项验证 programOf 生成的真实 invocation（特别是 arguments、setPids、numPids）与旧 schedule 的对应。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **迁移前验收状态（历史）：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 公开结论：带缓存和无缓存两个分支全部等价

- **`specification equivalence`** 对任意公开 `cached,g,pid0,pid1,R`（以原题参数名为准），保留原 IO 的 program 范围和 admissible。
- `RoundedExecution`、`RoundedDefinitions`、`RoundedSafety` 复用实际 FP32 load/算术/store 的源分解；`RoundedCachedMemory`、`RoundedUncachedMemory` 分别计算包括 mask fallback 与 signed 缓存元数据的真实 memory。使用 `RoundedGeometry` 中旧无缓存/缓存接口的访问窗口与 active/output 引理，将公开 InputCells、InBounds 连接到两边实际执行和 frame。 `RoundedSourcePair` 对任意真实 rounded backend 证明源码 Q 地址共享的等价。
- [FPEquiv.lean](FPEquiv.lean) 中 `uncached_equivalence`、`cached_equivalence`、`equivalence` 通过单程序 serialization 连接实际 pid/clearRegisters；`legal_inputs` 提供准入整表的非空合法输入；公理以 `#axiomsClean` 检查。
- 比较完整所选 program 的 Q/K 写回，不声称完整 host grid。未提供 GPU 加速计时。
