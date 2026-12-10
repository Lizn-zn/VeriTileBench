# 部分证明：dimension 完整 grid；global 保留

## VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP

- **结论：部分证明。** 已声明 `equivalenceDimension`；global 子题仍无公开结论。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。全局 argmax：先以任意顺序启动第一阶段全部 program（带主机标量 M/program_base），再启动第二阶段；按维 argmax：以任意顺序启动全部 program。IO 分别为输入行、已初始化索引窗口、两块 scratch 与选中索引，或输入张量与各行索引。admissible 保留旧定理的块大小、grid 覆盖、索引初始化与非空归约轴条件；旧定理里描述原生归约树的 `GlobalPrograms` 数据参数属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 字代数与给定归约树下证明两对程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `originalGlobal`: `fun _ => stages (JITBinding.first g.binding g.config g.index64) (JITBinding.second g.binding g.config) g.config`。
  - `candidateGlobal`: `fun _ => stages (JITProgramPair.candidateFirst g.binding g.config g.index64) (JITBinding.second g.binding g.config) g.config`。
  - `originalDimension`: `fun _ => [dimensionLaunch (JITSource.argmax_kernel_repairedKernel BoundSource.X BoundSource.O 128 128 index64) c]`。
  - `candidateDimension`: `fun _ => [dimensionLaunch (JITCandidate.argmax_kernel_shiftedKernel BoundSource.X BoundSource.O 128 128 index64) c]`。
- **候选源码说明（公开入口原文）：** The candidate's first stage uses BLOCK_SIZE=1024 shift strength reduction. / The candidate uses shift strength reduction on the 128-row tiles.
- **保留的旧 headline：** `specification global_equiv`, `specification dimension_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 实际迁移：dimension（已证明）

[FPEquiv.lean](FPEquiv.lean) 中的 `equivalenceDimension` 直接证明不变的 `originalDimension c index64 ≡[R] candidateDimension c index64`。范围为原始完整 grid 的所有合法 CTA，M/N/K 所有已公开配置（含非空 N 的公开条件）、两种 index64 路径、原有掩码和 source precision；两侧序列化任意且独立。

- `RoundedDimensionStep` / `RoundedDimensionLoop` 将 Legacy 的逐 chunk 递推迁移到真正的 Ext 后端：实际 FP32 load 舍入、NaN 旗标、左起离散 argmax、indexedMax 的真实 max/fallback、原始值 reread 和比较保留；不使用旧固定 Word 树或修改 FP 值。更新递推的同一初始输入区域决定性已证。
- `RoundedDimensionExecution`、`RoundedDimensionSafety` 连接全部实际循环、mask、整型输出与精确 frame；`RoundedDimensionGrid` 复用 Legacy 的组坐标、地址单射与 `JITPair.Dimension.kernel_run/kernel_safe`，连接完整独立 serialization 和各 output owner，输入区域不变。
- `RoundedDimensionPublic.completeDimension` 组装两侧成功、安全、输出单元一致和两侧 frame；`RoundedDimensionWitness.legal_dimension_inputs` 给出 outer=extent=inner=1、合法非空输入及整表舍入见证。所有公开及必要连接定理经 `#axiomsClean`。

## 实际迁移：global（仍 OPEN）

`RoundedGlobalGap` 已将 `JITPair.First.kernel_run/kernel_safe` 复用到当前真实的两 stage launch，证明实际同序全状态结果和安全一致；`no_strong_global_refutation` 排除“对所有 candidate serialization 均产生不同成功输出”的强反证。Legacy `JITNativeIO.implements` 需要 `Native.GlobalPrograms c` 的 complete 选择树；已形式化一个满足公开 block、midBlock、首 CTA active 几何但完整树不可构造的 config（`incomplete_tree`），且旧 `Typed.backend.fp32Load=id`。不能直接用旧原生规格替代实际 rounded 运行；还需证明真实第一阶段 selected-address 无掩码 reread 的越界排除、四种浮点/九种整数 scratch 转换（实际 partial truncation）的成功、任意序列化写入与实际第二阶段 gather。没有新增数值假设或改题面。

两子题均未提供 GPU 加速计时。
