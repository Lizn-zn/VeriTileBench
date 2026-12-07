# te_fused_attn_mla_dv — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

实际投影/注意力/梯度图包含 dot、显式窄化、分块归约和注意力归一化；下面列出的语句是本题原/候选差异的定位证据。

缺少本题不同阶段之间的数值对应：相同逻辑 Q/K/V 或梯度元素经过不同 dot 形状/精度/计划及 BF16/FP32 cast 后，在对应 score/probability/gradient 位置相同；若 max、exp、sum、log 或 rsqrt 路径改变，还需要其实际中间值的有限/非零 guard 与同舍入的归约、归一化关系。MMA-ADD-ZERO 只管零累积，不能消除不同的非零乘积图或移动的窄化。不能用实数 attention 恒等式代替。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L30: `r0_value = tl.where((r0_z % $(128)) >= ((r0_z / $(128)) % $(128)) + $(1), true, false)`
  Candidate: L118: `r0_value = tl.load($(input0_ptr) + ((((r0_z / $(98304)) % $(2)) * $(98304)) + (((r0_z / $(24576)) % $(4)) * $(24576)) + (((r0_z / $(192)) % $(128)) * $(192)) + (r0_z % $(192))), dtype=tl.bfloat16)`
- Original: L34: `r1_value = tl.where(tl.load($(vtriu_ptr) + ((((r1_z / $(128)) % $(128)) * $(128)) + (r1_z % $(128))), dtype=tl.int1), tl.cast(-338953138925153547590470800371487866880.0, tl.bfloat16), tl.cast(0.0, tl.bfloat16))`
  Candidate: L123: `r1_value = tl.load($(input1_ptr) + ((((r1_z / $(98304)) % $(2)) * $(98304)) + (((r1_z / $(24576)) % $(4)) * $(24576)) + (((r1_z / $(192)) % $(128)) * $(192)) + (r1_z % $(192))), dtype=tl.bfloat16)`
- Original: L59: `r5_value = tl.load($(vadd_ptr) + ((((r5_z / $(65536)) % $(2)) * $(65536)) + (((r5_z / $(16384)) % $(4)) * $(16384)) + (((r5_z / $(128)) % $(128)) * $(128)) + (r5_z % $(128))), dtype=tl.bfloat16)`
  Candidate: L147: `r5_value = tl.where(tl.load($(candidate_vgt_ptr) + ((((r5_z / $(128)) % $(128)) * $(128)) + (r5_z % $(128))), dtype=tl.int1), -inf, tl.load($(candidate_vmul_ptr) + ((((r5_z / $(65536)) % $(2)) * $(65536)) + (((r5_z / $(1…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.where: 2 → 1；tl.cast: 3 → 2；.to(tl.bfloat16): 6 → 2；.to(tl.float32): 2 → 6。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

word/native 层计算不能自动成为整表 rounding 的反例。需要把相同输入、精度、实际 primitive 调用及所有规则证书连接到 RoundedExt，并证明合法界内两边都安全成功且公开输出确实不同。未完成该连接。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
