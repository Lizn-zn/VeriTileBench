# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动全部 program（旧定理对 work 的任意排列成立，与 launch 内任意顺序一致；沿用旧 invocation 的 pid、numPids 与寄存器清空）；旧 ArrayProgramIO 的读足迹依赖元数据（稀疏 gather），所以用新适配器 ofArrayUpTo：每个数组按容量 caps 取整段，caps 为题目参数，admissible 要求旧 IO 从元数据算出的全部读偏移落在容量内（旧 InBounds 对足迹的要求），再加旧序列长度域与 Separated/Contiguous/0<BM/0<BN；输出窗口为旧 IO 的 address/active。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意运行时与比较指令集，在分离、连续布局、正块大小与 work 为全部 program 的排列时证明完整 grid 等价，唯一改变是融合 FP32 零块赋值与其后的掩码选择。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (kernel c) c`。
  - `candidate`: `fun _ => launches (FusedMask.kernel c) c`。
- **候选源码说明（公开入口原文）：** The candidate fuses an FP32 zero-tile assignment with the masked selection that follows it.
- **保留的旧 headline：** `specification fused_mask_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
