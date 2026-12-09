# local_adamw_multi_triton_vs_loop — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

实际优化器/归一化程序图可能改变乘加融合、系数、dot/Gram 或归约与中间存储布局。具体不同阶段见下。

缺少实际 FP32 FMA/分开乘加、乘一或零项的 guard 与 literal 转换证明，以及分块范数/Gram/迭代中间值的同一舍入关系。若有 BF16 cast 或除法/rsqrt，须证明其实际 operands 一致、分母非零；不能从实数优化器公式或 FMA 单条规则直接推出整个更新。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L314: `r1_value = (tl.load($(parameter0_ptr) + r1_z, dtype=tl.float32) * 0.99999)`
  Candidate: L2284: `r1_value = tl.fma(tl.cast(tl.load($(parameter0_ptr) + r1_z, dtype=tl.float32), tl.float32), tl.cast(0.99999, tl.float32), tl.cast(0.0, tl.float32))`
- Original: L324: `r3_value = (0.0 * 0.999)`
  Candidate: L2294: `r3_value = tl.fma(tl.cast(0.09999999999999998, tl.float32), tl.cast(tl.load($(candidate_vsub_ptr) + r3_z, dtype=tl.float32), tl.float32), tl.cast(0.0, tl.float32))`
- Original: L329: `r4_value = (tl.load($(vmul_1_ptr) + r4_z, dtype=tl.float32) + 0.0010000000000000009 * tl.load($(vto_copy_ptr) + r4_z, dtype=tl.float32) * tl.load($(vto_copy_ptr) + r4_z, dtype=tl.float32))`
  Candidate: L2299: `r4_value = tl.fma(tl.cast(tl.load($(candidate_vto_copy_ptr) + r4_z, dtype=tl.float32), tl.float32), tl.cast(tl.load($(candidate_vto_copy_ptr) + r4_z, dtype=tl.float32), tl.float32), tl.cast(0.0, tl.float32))`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.fma: 0 → 224；tl.cast: 0 → 672；.to(tl.float32): 289 → 385。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未完成满足整张表、合法界内参数/梯度和完整 pair 安全执行且最终输出不同的见证。既有选定原语模型不自动构成公共反证。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
