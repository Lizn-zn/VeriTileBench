# local_muon_ns_schedule_bmm_vs_loop — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

实际优化器/归一化程序图可能改变乘加融合、系数、dot/Gram 或归约与中间存储布局。具体不同阶段见下。

缺少实际 FP32 FMA/分开乘加、乘一或零项的 guard 与 literal 转换证明，以及分块范数/Gram/迭代中间值的同一舍入关系。若有 BF16 cast 或除法/rsqrt，须证明其实际 operands 一致、分母非零；不能从实数优化器公式或 FMA 单条规则直接推出整个更新。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L185: `r1_value = tl.where((((r1_z / $(32768)) % $(4)) == $(0)), tl.load($(vlerp_ptr) + ((((r1_z / $(128)) % $(256)) * $(128)) + (r1_z % $(128))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))`
  Candidate: L1524: `r1_value = (tl.load($(input0_ptr) + ((((r1_z / $(32768)) % $(4)) * $(32768)) + (((r1_z / $(128)) % $(256)) * $(128)) + (r1_z % $(128))), dtype=tl.bfloat16) + (tl.load($(candidate_vlerp_ptr) + ((((r1_z / $(32768)) % $(4))…`
- Original: L190: `r2_value = (tl.load($(input0_ptr) + ((((r2_z / $(128)) % $(256)) * $(128)) + (r2_z % $(128))), dtype=tl.bfloat16) + (tl.load($(vselect_scatter_ptr) + ((((r2_z / $(128)) % $(256)) * $(128)) + (r2_z % $(128))), dtype=tl.bf…`
  Candidate: L1530: `r2_value = tl.sqrt(tl.sum(tl.load($(candidate_vlerp_1_ptr) + ((r2_z[:, None] * $(32768)) + ((r2_lane[None, :] % $(256)) * $(128)) + ((r2_lane[None, :] / $(256)) % $(128))), dtype=tl.bfloat16) * tl.load($(candidate_vlerp_…`
- Original: L196: `r3_value = tl.sqrt(tl.sum(tl.load($(vlerp_1_ptr) + (((r3_lane[None, :] % $(256)) * $(128)) + ((r3_lane[None, :] / $(256)) % $(128))), dtype=tl.bfloat16) * tl.load($(vlerp_1_ptr) + (((r3_lane[None, :] % $(256)) * $(128)) …`
  Candidate: L1535: `r3_value = tl.maximum(tl.load($(candidate_vlinalg_vector_norm_ptr) + r3_z, dtype=tl.bfloat16), tl.cast(0.0000001, tl.bfloat16))`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 120 → 30；tl.sum: 4 → 1；tl.sqrt: 4 → 1；tl.where: 12 → 0；tl.cast: 11 → 4；.to(tl.bfloat16): 160 → 37。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未完成满足整张表、合法界内参数/梯度和完整 pair 安全执行且最终输出不同的见证。既有选定原语模型不自动构成公共反证。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
