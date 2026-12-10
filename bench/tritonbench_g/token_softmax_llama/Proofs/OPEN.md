# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。work 为主机给出的 program 列表（与 RealCorrect 相同），两侧在一次 launch 中以任意顺序启动这些 program（清空寄存器）；IO 与 TokenSoftmaxBloom.SoftmaxIO.io（与 PublicIO.realIO 共用） 相同；admissible 取 RealCorrect IO 已有的 Unique（元数据非负且活动输出格互异），使 program 顺序无关。旧定理是单 program 源码等价，无条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下证明两份完整单 program FP32 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.ofInvocations (kernel .fp32 p) (work.map (TokenSoftmaxBloom.SoftmaxIO.invocation Exact.back p))]`。
  - `candidate`: `fun _ => [.ofInvocations (KernelSource.candidateKernel p) (work.map (TokenSoftmaxBloom.SoftmaxIO.invocation Exact.back p))]`。
- **候选源码说明（公开入口原文）：** The candidate commutes its integer length-address product.
- **保留的旧 headline：** `specification token_softmax_source_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

旧 Model/Grid 的主执行依赖 Separate；公开 admissible 只有 TokenSoftmaxBloom.SoftmaxIO.Unique。两个独立 grid order 的输入读保持仍未证明，并须绑定当前 rounded load/exp/reduction。不得把旧命题额外 Separate 隐藏进 public proof。


## 本次实际完整 grid 迁移核对（仍 OPEN）

现已在 [token_softmax_llama/Proofs/RoundedPair.lean](../../token_softmax_llama/Proofs/RoundedPair.lean) 直接证明真实 Structural 后端上两份源码的完整 Option 执行及 TraceSafe 一致，不将旧默认精度 wrapper 当作实际后端。复用 Legacy 的 `Grid.whole`、`IOSchedule.complete`、`IOSafety.schedule`、`IOBinding.unique` 与实际序列化 bridge，已证明 **`0 < p.width` 且 `Grid.Separate p`** 下的完整公开 work-list 判断（`equivalence_of_positive_separate`）。每份允许的独立序列化均成功且安全，所有活动输出逐格相等并保持 exterior frame；任意重复的合法相同 PID 也保留。条件定理不增加公开前提，也不计为无条件 headline。

[实际零轴障碍](../../token_softmax_llama/Proofs/RoundedEmptyAxis.lean) 给出 `emptyParameters`（width=0，单个合法 work PID，start=length=0；元数据非负且 active output 唯一条件成立），在整表 `nearestExactSingle_admitsTable`、`StandardInputs`、公开 InBounds 与 InputCells 下有非空见证（`legal_empty`、`legal_empty_bloom`）。`source_empty` 和 `public_empty_run` / `public_empty_run_bloom` 对两份源码和各自全部公开允许的序列化证明真实执行为 `none`，因为 `tl.max` reduction 的实际非空轴检查失败。这不是 GPU 测量。公开域缺少正 width；另缺旧 `Grid.Separate` 或等价的重叠相容证明，不能直接用旧 `Grid.whole` 无条件迁移。双方均失败不满足强反证的两份真实成功执行要求，所以仍 OPEN。所有上述正式辅助结论只使用 `#axiomsClean` 允许的标准基底；没有改公开 IO、题面、kernel、Legacy 或 GPU 性能说明。
