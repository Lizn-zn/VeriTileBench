# local_rope_interleave — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

旋转位置编码在频率生成、角度/三角函数、pair 重排、乘加和 cast 位置上存在实际图差异。

缺少对应频率/位置的 rounded phase 相等（包括 literal、pow/exp/乘法及角度 cast），以及 sin/cos 的实际参数与结果、两臂乘加/符号和 BF16/FP32 存储相容性。若乘加融合，须验证 FMA-CONTRACT 适用的实际 operands；整数旋转 pair 的坐标和 metadata 也须连接。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L75: `r6_value = tl.dot(r6_left, r6_right)`
  Candidate: L225: `r6_value = tl.where(r6_z < $(64), (tl.cast((r6_z - $(0)), tl.int64) * tl.full([], $(2), dtype=tl.int64)), (tl.full([], $(1), dtype=tl.int64) + (tl.cast((r6_z - $(64)), tl.int64) * tl.full([], $(2), dtype=tl.int64))))`
- Original: L80: `r7_value = tl.where((r7_z % $(128)) < $(64), tl.load($(vbmm_ptr) + (((((r7_z % $(128)) - $(0)) % $(64)) * $(128)) + ((r7_z / $(128)) % $(128))), dtype=tl.float32), tl.load($(vbmm_ptr) + (((((r7_z % $(128)) - $(64)) % $(6…`
  Candidate: L229: `r7_value = tl.cos(tl.load($(candidate_vmul_1_ptr) + ((((r7_z / $(128)) % $(128)) * $(64)) + ((((((r7_z / $(128)) % $(128)) * $(128)) + (r7_z % $(128))) / $(2)) % $(64))), dtype=tl.float32))`
- Original: L120: `r15_value = (tl.load($(input0_ptr) + ((((r15_z / $(131072)) % $(2)) * $(262144)) + (((r15_z / $(8192)) % $(16)) * $(16384)) + (((r15_z / $(64)) % $(128)) * $(128)) + ((r15_z % $(64)) * $(2)) + $(1)), dtype=tl.bfloat16) *…`
  Candidate: L269: `r15_value = tl.where((r15_z % $(2)) < $(1), tl.load($(candidate_vneg_ptr) + ((((r15_z / $(4096)) % $(128)) * $(2048)) + (((r15_z / $(2048)) % $(2)) * $(1024)) + (((r15_z / $(128)) % $(16)) * $(64)) + ((r15_z / $(2)) % $(…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 1 → 0；tl.where: 2 → 3；tl.cast: 2 → 3；.to(tl.float32): 12 → 10。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

不同 phase 或 cast 可以导致不同值，但还需在整表模型中把差异传到公开输出；旧 word/FP 见证未完成该连接。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
