# local_fa4_mla_prefill — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

实际投影/注意力/梯度图包含 dot、显式窄化、分块归约和注意力归一化；下面列出的语句是本题原/候选差异的定位证据。

缺少本题不同阶段之间的数值对应：相同逻辑 Q/K/V 或梯度元素经过不同 dot 形状/精度/计划及 BF16/FP32 cast 后，在对应 score/probability/gradient 位置相同；若 max、exp、sum、log 或 rsqrt 路径改变，还需要其实际中间值的有限/非零 guard 与同舍入的归约、归一化关系。MMA-ADD-ZERO 只管零累积，不能消除不同的非零乘积图或移动的窄化。不能用实数 attention 恒等式代替。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L33: `r0_value = tl.where((r0_z % $(576)) < $(64), tl.load($(input0_ptr) + ((((r0_z / $(589824)) % $(2)) * $(65536)) + (((r0_z / $(4608)) % $(128)) * $(512)) + (((r0_z / $(576)) % $(8)) * $(64)) + (((r0_z % $(576)) - $(0)) % $…`
  Candidate: L156: `r0_value = tl.load($(input0_ptr) + ((((r0_z / $(64)) % $(128)) * $(512)) + (((r0_z / $(8192)) % $(8)) * $(64)) + (r0_z % $(64))), dtype=tl.bfloat16)`
- Original: L38: `r1_value = tl.where((r1_z % $(576)) < $(64), tl.load($(input1_ptr) + ((((r1_z / $(73728)) % $(2)) * $(8192)) + (((r1_z / $(576)) % $(128)) * $(64)) + (((r1_z % $(576)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.load($(inp…`
  Candidate: L161: `r1_value = tl.load($(input1_ptr) + ((((r1_z / $(64)) % $(128)) * $(64)) + (r1_z % $(64))), dtype=tl.bfloat16)`
- Original: L43: `r2_value = tl.where((r2_z % $(128)) >= ((r2_z / $(128)) % $(128)) + $(1), true, false)`
  Candidate: L171: `r2_value = tl.dot(r2_left, r2_right)`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 2 → 6；tl.sum: 1 → 2；tl.exp: 2 → 4；tl.where: 4 → 3；tl.max: 2 → 4；tl.cast: 3 → 4；.to(tl.bfloat16): 8 → 5；.to(tl.float32): 2 → 20。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [Witness.lean](FP/Witness.lean)：`VeriTile.Bench.PretrainKernels.local_fa4_mla_prefill.FPWitness.run_witness`，结果节选：`left.mem "out" 0=bf16Cell nan16 ∧ right.mem "out" 0=bf16Cell plus16`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

word/native 层计算不能自动成为整表 rounding 的反例。需要把相同输入、精度、实际 primitive 调用及所有规则证书连接到 RoundedExt，并证明合法界内两边都安全成功且公开输出确实不同。未完成该连接。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
