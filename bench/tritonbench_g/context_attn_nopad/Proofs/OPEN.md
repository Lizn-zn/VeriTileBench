# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在所选 grid 上以任意顺序启动所有 program（设置 num_programs）；IO 与 IOData.io 的通道、窗口与掩码相同；admissible 保留旧定理的输出与元数据区域分离条件，以及元数据等于调用的 start/length 的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意 FP 后端运算与空规则集下证明两份完整所选 grid 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (KernelOnly.kernel c r) (jobs c r)]`。
  - `candidate`: `fun _ => [.ofInvocations (blockStartReusedFP32 c.layout r c.scale) (jobs c r)]`。
- **候选源码说明（公开入口原文）：** The candidate reuses the previously computed scalar block origin.
- **保留的旧 headline：** `specification block_start_reused_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移验收

- **仍 OPEN。** `RoundedOrdering.lean:same_source` 直接实例化 Legacy 的 `SourcePair.same_run/same_safe` 到任意实际 `Algebra Ext`，保留两侧完整状态（包括失败）及 trace safety。`no_strong_refutation` 用 `schedule_congruence` 证明任一原版序列化都存在同序的候选，排除必须在所有候选顺序均产生不同安全成功输出的强反证（不等同于已证明公开等价）。
- `RoundedAliasWitness.lean:legitimate_alias` 给出 B=H=1、length=129、D=16、两行块的实际公开合法输入，`r.out=r.value`，output row stride=0；整表 nearestExactSingle、StandardInputs、InBounds 与 exact InputCells 均有证书。两个不同行（0、128）为 active，两个输出地址和 V 的首输入地址完全相同。
- Legacy `PairEquivalence.equivalent` 通过 `IOData.complete` 仅处理固定 `FPHost.jobs c` 顺序。当前 admission 仅排除输出与 start/sequence 元数据别名，没有输出非重叠和浮点 read/write 隔离。因而原证明不能提供任意两套独立序列化的结果一致。缺的是覆盖实际 alias/stride 的独立序列化不变量（或题面明确的非干扰合同）；即便另证 backend 端口相等，也不能直接调用同序定理。这里未证明两个顺序形成不同数值输出，不把该地址重叠见证冒充实际强反例。
- 以上辅助定理均通过 `#axiomsClean`，公开题面和 Legacy 保持原样。保持完整选定 grid 范围，不宣称 GPU 实测或速度优势。
