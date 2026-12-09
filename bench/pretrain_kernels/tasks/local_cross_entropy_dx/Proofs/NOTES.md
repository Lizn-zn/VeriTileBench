# local_cross_entropy_dx — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

比较 token/词表分块 loss 或逆传图；归约、概率、log 或中间 cast 的实际顺序由源码决定。

缺少分块 logits 归约与完整 vocab 归约的 rounded 对应，以及 max/exp/log、分母非零、label/ignore mask 后实际中间 operands 与概率/梯度窄化的相容性。若仅某个索引变化，须先证明相同 active lanes。FP32 算术表不自动证明不同 logsumexp 实现或 FP32/BF16 传输等价。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L98: `r9_value = (tl.load($(vto_copy_ptr) + ((((r9_z / $(2048)) % $(128)) * $(2048)) + (((r9_z / $(1024)) % $(2)) * $(1024)) + (r9_z % $(1024))), dtype=tl.float32) - tl.load($(vmax_1_value_ptr) + ((((r9_z / $(2048)) % $(128)) …`
  Candidate: L290: `r9_value = tl.exp(tl.load($(candidate_vsub_3_ptr) + ((((r9_z / $(2048)) % $(128)) * $(2048)) + (((r9_z / $(1024)) % $(2)) * $(1024)) + (r9_z % $(1024))), dtype=tl.float32))`
- Original: L103: `r10_value = tl.exp(tl.load($(vsub_3_ptr) + ((((r10_z / $(2048)) % $(128)) * $(2048)) + (((r10_z / $(1024)) % $(2)) * $(1024)) + (r10_z % $(1024))), dtype=tl.float32))`
  Candidate: L295: `r10_value = (tl.load($(candidate_vexp_1_ptr) + ((((r10_z / $(2048)) % $(128)) * $(2048)) + (((r10_z / $(1024)) % $(2)) * $(1024)) + (r10_z % $(1024))), dtype=tl.float32) / tl.load($(candidate_vsum_1_ptr) + ((((r10_z / $(…`
- Original: L118: `r13_value = -tl.load($(vmul_ptr) + ((((r13_z / $(2048)) % $(128)) * $(2048)) + (((r13_z / $(1024)) % $(2)) * $(1024)) + (r13_z % $(1024))), dtype=tl.float32)`
  Candidate: L309: `r13_value = tl.where(tl.load($(candidate_veq_ptr) + ((((r13_z / $(2048)) % $(128)) * $(2048)) + (((r13_z / $(1024)) % $(2)) * $(1024)) + (r13_z % $(1024))), dtype=tl.int1), tl.load($(candidate_vsub_4_ptr) + ((((r13_z / $…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.sum: 2 → 1；tl.where: 3 → 2；tl.cast: 4 → 2；.to(tl.float32): 25 → 14。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

已有 word 路径（如有）不是 AdmitsTable 见证。还需要相同合法 token/label 和标准界内输入、同模型安全执行和输出不等。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
