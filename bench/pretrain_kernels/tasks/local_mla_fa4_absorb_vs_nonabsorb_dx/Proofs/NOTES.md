# local_mla_fa4_absorb_vs_nonabsorb_dx — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

实际投影/注意力/梯度图包含 dot、显式窄化、分块归约和注意力归一化；下面列出的语句是本题原/候选差异的定位证据。

缺少本题不同阶段之间的数值对应：相同逻辑 Q/K/V 或梯度元素经过不同 dot 形状/精度/计划及 BF16/FP32 cast 后，在对应 score/probability/gradient 位置相同；若 max、exp、sum、log 或 rsqrt 路径改变，还需要其实际中间值的有限/非零 guard 与同舍入的归约、归一化关系。MMA-ADD-ZERO 只管零累积，不能消除不同的非零乘积图或移动的窄化。不能用实数 attention 恒等式代替。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L450: `r49_value = tl.dot(r49_left, r49_right)`
  Candidate: L1703: `r49_value = tl.dot(r49_left, r49_right)`
- Original: L465: `r51_value = tl.where((r51_z % $(192)) < $(128), tl.load($(vmm_1_ptr) + ((((((((r51_z / $(1536)) % $(256)) * $(1024)) + (((r51_z / $(192)) % $(8)) * $(128)) + ((r51_z % $(192)) - $(0))) / $(131072)) % $(2)) * $(196608)) +…`
  Candidate: L1722: `r51_value = tl.dot(r51_left, r51_right)`
- Original: L470: `r52_value = tl.where((r52_z % $(192)) < $(128), tl.load($(vbmm_ptr) + ((((((((r52_z / $(1536)) % $(256)) * $(1024)) + (((r52_z / $(192)) % $(8)) * $(128)) + ((r52_z % $(192)) - $(0))) / $(1024)) % $(256)) * $(1024)) + ((…`
  Candidate: L1727: `r52_value = tl.where((r52_z % $(192)) < $(128), tl.load($(candidate_vmm_1_ptr) + ((((((((r52_z / $(1536)) % $(256)) * $(1024)) + (((r52_z / $(192)) % $(8)) * $(128)) + ((r52_z % $(192)) - $(0))) / $(131072)) % $(2)) * $(…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 21 → 25；tl.sum: 9 → 11；tl.exp: 4 → 8；tl.log: 0 → 2；tl.where: 21 → 19；tl.max: 4 → 8；tl.cast: 35 → 32；.to(tl.bfloat16): 83 → 77；.to(tl.float32): 73 → 104。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [SparseWitness.lean](FP/SparseWitness.lean)：`VeriTile.Bench.PretrainKernels.local_mla_fa4_absorb_vs_nonabsorb_dx.SparseWitness.run_witness`，结果节选：`a.mem "out" 0 = bf plus16 ∧ b.mem "out" 0 = bf nan16`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

word/native 层计算不能自动成为整表 rounding 的反例。需要把相同输入、精度、实际 primitive 调用及所有规则证书连接到 RoundedExt，并证明合法界内两边都安全成功且公开输出确实不同。未完成该连接。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
