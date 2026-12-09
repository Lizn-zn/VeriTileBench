# local_mla_rope_fused_dq — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

旋转位置编码在频率生成、角度/三角函数、pair 重排、乘加和 cast 位置上存在实际图差异。

缺少对应频率/位置的 rounded phase 相等（包括 literal、pow/exp/乘法及角度 cast），以及 sin/cos 的实际参数与结果、两臂乘加/符号和 BF16/FP32 存储相容性。若乘加融合，须验证 FMA-CONTRACT 适用的实际 operands；整数旋转 pair 的坐标和 metadata 也须连接。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L79: `r6_value = tl.dot(r6_left, r6_right)`
  Candidate: L254: `r6_value = tl.where((r6_z % $(8)) < $(4), tl.load($(candidate_vmul_1_ptr) + ((((r6_z / $(8)) % $(128)) * $(4)) + (((r6_z % $(8)) - $(0)) % $(4))), dtype=tl.float32), tl.load($(candidate_vmul_1_ptr) + ((((r6_z / $(8)) % $…`
- Original: L84: `r7_value = tl.where((r7_z % $(8)) < $(4), tl.load($(vbmm_ptr) + (((((r7_z % $(8)) - $(0)) % $(4)) * $(128)) + ((r7_z / $(8)) % $(128))), dtype=tl.float32), tl.load($(vbmm_ptr) + (((((r7_z % $(8)) - $(4)) % $(4)) * $(128)…`
  Candidate: L259: `r7_value = tl.cos(tl.load($(candidate_vcat_ptr) + ((((r7_z / $(8)) % $(128)) * $(8)) + (r7_z % $(8))), dtype=tl.float32))`
- Original: L99: `r10_value = tl.sin(tl.load($(vcat_2_ptr) + ((((r10_z / $(8)) % $(128)) * $(8)) + (r10_z % $(8))), dtype=tl.float32))`
  Candidate: L274: `r10_value = tl.where((r10_z % $(8)) < $(4), tl.load($(candidate_vmul_1_ptr) + ((((r10_z / $(8)) % $(128)) * $(4)) + (((r10_z % $(8)) - $(0)) % $(4))), dtype=tl.float32), tl.load($(candidate_vmul_1_ptr) + ((((r10_z / $(8)…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 1 → 0；tl.where: 4 → 6；tl.cast: 4 → 5；.to(tl.bfloat16): 13 → 15。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [QueryWitness.lean](FP/QueryWitness.lean)：`VeriTile.Bench.PretrainKernels.local_mla_rope_fused_dq.FPWitness.run_witness`，结果节选：`left.mem "out" 0=Cell.mk .bf16 (store16 minus16) ∧ right.mem "out" 0=Cell.mk .bf16 (store16 plus16)`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

不同 phase 或 cast 可以导致不同值，但还需在整表模型中把差异传到公开输出；旧 word/FP 见证未完成该连接。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
