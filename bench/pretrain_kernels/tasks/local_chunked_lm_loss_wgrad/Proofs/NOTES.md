# local_chunked_lm_loss_wgrad — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

比较 token/词表分块 loss 或逆传图；归约、概率、log 或中间 cast 的实际顺序由源码决定。

缺少分块 logits 归约与完整 vocab 归约的 rounded 对应，以及 max/exp/log、分母非零、label/ignore mask 后实际中间 operands 与概率/梯度窄化的相容性。若仅某个索引变化，须先证明相同 active lanes。FP32 算术表不自动证明不同 logsumexp 实现或 FP32/BF16 传输等价。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L74: `r3_value = tl.dot(r3_left, r3_right)`
  Candidate: L456: `r4_value = tl.dot(r4_left, r4_right)`
- Original: L102: `r8_value = tl.exp(tl.load($(vsub_ptr) + ((((r8_z / $(1024)) % $(320)) * $(1024)) + (r8_z % $(1024))), dtype=tl.float32))`
  Candidate: L479: `r8_value = (tl.load($(candidate_vto_copy_6_ptr) + ((((r8_z / $(1024)) % $(96)) * $(1024)) + (r8_z % $(1024))), dtype=tl.float32) - tl.load($(candidate_vmax_5_value_ptr) + ((r8_z / $(1024)) % $(96)), dtype=tl.float32))`
- Original: L108: `r9_value = tl.sum(tl.load($(vexp_ptr) + ((r9_z[:, None] * $(1024)) + r9_lane[None, :]), dtype=tl.float32), axis=1)`
  Candidate: L484: `r9_value = tl.exp(tl.load($(candidate_vsub_12_ptr) + ((((r9_z / $(1024)) % $(96)) * $(1024)) + (r9_z % $(1024))), dtype=tl.float32))`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 2 → 8；tl.sum: 2 → 12；tl.exp: 2 → 8；tl.log: 0 → 4；tl.where: 4 → 13；tl.max: 1 → 4；tl.cast: 5 → 17；.to(tl.bfloat16): 4 → 10；.to(tl.float32): 27 → 154。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [Witness.lean](FP/Witness.lean)：`VeriTile.Bench.PretrainKernels.local_chunked_lm_loss_wgrad.FPWitness.run_witness`，结果节选：`left.mem "out" 64=bf plus16 ∧ right.mem "out" 64=bf unit16`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

已有 word 路径（如有）不是 AdmitsTable 见证。还需要相同合法 token/label 和标准界内输入、同模型安全执行和输出不等。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
