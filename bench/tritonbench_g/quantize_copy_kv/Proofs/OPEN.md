# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每个 token 启动一个 program，以任意顺序；IO 为目标元数据与输入行、以及按目标位置写入的 int8 编码与 FP16 scale；admissible 保留旧定理的宽度为正、heads≤height、目标互异条件，以及元数据等于 dest 的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 算术模型与空规则集下，于同一元数据/输入域上证明两份完整调度等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (kernel Bool.false p) (jobs Bool.false p count)]`。
  - `candidate`: `fun _ => [.ofInvocations (kernel Bool.true p) (jobs Bool.true p count)]`。
- **候选源码说明（公开入口原文）：** The candidate commutes one integer address product.
- **保留的旧 headline：** `specification kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

实际量化的非零 max 分支先形成缩放量，再做低精度 scale cast 后除法/floatToInt；StandardInputs 只给幅值上界，不给远离零的下界。需证明真实舍入后除数非零且转换可定义（例如非零 scale 在对应精度不下溢，量化码在目标范围）；旧 native total conversion 不足。两边可能同时不能执行，不能把这样的情形随意登记为强反证。
