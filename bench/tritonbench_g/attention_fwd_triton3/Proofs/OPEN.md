# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 按现有 Real 窗口把六个输入端口与三个输出端口在整个 grid 上展平。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 表达式模型上、空规则集下证明两份完整 grid 源码等价（ArrayProgramIO）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Kernels.source (ScaleBinding.template c)) c]`。
  - `candidate`: `fun _ => [launch (Kernels.keyMaskCSE (ScaleBinding.template c)) c]`。
- **候选源码说明（公开入口原文）：** The candidate computes the key mask once per block.
- **保留的旧 headline：** `specification key_mask_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 该候选改变表达式/加载或 mask 的求值位置、循环/配置或调度；需要相应的 loop invariant、读写别名/覆盖或 mask 等价证明（依实际候选），不能从单次输出公式直接得出全部序列化执行一致。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy / bridge 迁移（仍 OPEN）

- [RoundedConnection.lean](RoundedConnection.lean) 对原 source 与 CSE candidate 的实际前缀、24 条循环体、尾部及动态 signed range 逐句建立任意 RoundedExt 模型到 Legacy Ops 的执行等式。保留实际 typed dot、sum/max 计划及 scale template。
- [RoundedOrdering.lean](RoundedOrdering.lean) 的 `same_order` 使用 `Reference.complete_schedule` 和 `KeyMaskCSE.complete_schedule` 对任意相同 CTA 顺序证明实际成功执行与完整 memory 一致；`no_strong_refutation` 利用合法同序 candidate 排除强反证。不假定两侧选同样的序列化作为公开等价性。
- [RoundedOwnership.lean](RoundedOwnership.lean) 的 `legitimate_overlap` 给出 B=H=HK=1、NQ=32、NK=16、D=BM=BN=16、O 的 row stride=0 的合法非空完整 grid 输入，整表模型、标准界与 exact input cells、容量均满足。公开 admission 只有 BN>0；该几何违反 Legacy `Host.Valid`，输出 owner 不唯一。
- 尚缺公开 admission 下独立顺序的 readback 与 safety/frame 连接（Legacy 注入性/几何条件并不由题面推出）。上面的重叠见证并未证明某两个顺序实际数值不同。不能增加条件或据此写 refutation，保留 OPEN。无 GPU 加速计时。
