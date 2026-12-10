# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LlamaFFScalarCast.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动 Grid.count p 个 program（沿用旧 job 的 pid 与 setPids）；IO 由旧 ArrayProgramIO 经新适配器 ofArray 得到：每个输入数组限制在旧 IO 的有限读足迹上（与输入值无关），FP16 视图与 int8 字节视图在同一缓冲区上保留为两个通道，输出为整个 FP16 输出张量；admissible 为旧 byteDomain 限制到被读取的字节。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意标量/K16 原语模型与全部可接受 half/int8 载荷证明完整 grid 等价，只交换有符号整数输出下标乘法，不使用浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (source p) p`。
  - `candidate`: `fun _ => launches (PairSource.candidate p) p`。
- **候选源码说明（公开入口原文）：** The candidate commutes the signed output row-index multiplication.
- **保留的旧 headline：** `specification source_equivalence`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy / bridge 迁移（仍 OPEN）

- [RoundedOrdering.lean](RoundedOrdering.lean) 的 `same_source` / `no_strong_refutation` 复用 Legacy `PairSource.exact/safe_iff`，直接在真实 RoundedExt 后端、任取同一完整 CTA 顺序比较两侧（保留程序绑定），排除强反证，但不把同序结论当作独立序列化的公开等价。
- `global_byte_gap` 给出合法非空 grid（rows=columns=inner=1、byte=true）的整表模型和标准输入/容量/ exact-cell 见证。W1 的未读 offset 1 可以保留 int 200；该单元不在公开已绑定 read footprint 内，因此旧 `Execution.ByteValues` 的全地址 int8 前提不能从公开 admissible / InputCells 推出。需要将 Legacy 循环和 safety 前提按实际 reached read 缩小到有限足迹，不是修改公开题目。
- Legacy `Arithmetic.model` 还固定 64-lane butterfly reduction 和 K16 MMA chain，而公开后端的 `Plans` 按每个输出坐标选择任意树/融合链。尚未建立保留全部实际计划的循环不变量/独立 grid readback；不能把固定剖面替换成 r 的普适规则。以上定理均接受公理审计；保留 OPEN，无 GPU 性能证据。
