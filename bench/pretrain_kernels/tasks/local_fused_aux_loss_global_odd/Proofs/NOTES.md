# local_fused_aux_loss_global_odd — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

原程序先按列求和、乘列权重、再求和并乘系数；candidate 以 2*configurationSmCount 个交错 block 计算 FP32 partial，将系数提前乘入每个 partial，再用 FP64 累加并收窄为 FP32。

缺少对每个 admissible SM 数和归约计划的分块求和合并关系：列求和/乘权重/乘系数与 partial 累加之间须保持实际 rounded 结果，尤其 FP64 合并与 FP32 原归约的跨精度相容性、归约中间有限性和常量转换。现有 FP32 ADD-ASSOC、MUL-DISTRIB 不直接足以得到该跨精度关系。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L25: `r0_value = tl.sum(tl.load($(input0_ptr) + ((r0_lane[None, :] * $(128)) + r0_z[:, None]), dtype=tl.float32), axis=1)`
  Candidate: L67: `r0_partial = tl.sum(r0_colsum * tl.load($(input1_ptr) + (r0_col % $(128)), dtype=tl.float32), axis=0) * 0.000000012666132155889689`
- Original: L36: `r2_value = tl.sum(tl.load($(vmul_ptr) + r2_lane[None, :], dtype=tl.float32), axis=1)`
  Candidate: （该侧没有对应语句）
- Original: L46: `value = tl.load($(vmul_1_ptr) + $(0), dtype=tl.float32)`
  Candidate: L89: `value = tl.load($(candidate_vaux_forward_ptr) + $(0), dtype=tl.float32)`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：.to(tl.float32): 4 → 2；.to(tl.float64): 0 → 1。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未找到同时满足整表、FP64 累加约束、合法 SM metadata 和 StandardInputs 且输出不同的具体见证。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
