# local_mlp_fc2_wgrad — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

原/候选在 GEMM、偏置/累加 epilogue、拼接或 scratch store/load 路径上不同。具体 dot 参数、dtype 和 cast 位置见下方。

缺少逐输出元素的同舍入 dot 对应（相同有效非零乘积及累加计划，或可由 MMA-ADD-ZERO 验证的零填充），以及移动 bias/scale 或 accumulator 写回时 FP32 存取与 BF16 narrowing 的相容性。出现 *1 时须把 MUL-ONE 的 finite guard 绑定到实际 epilogue 操作数，必要时证明常量转换。在纯拼接/拆分列的情形无需额外数值规则，应先证明相同的 dot operands/plan 和读取窗口。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L46: `r2_value = tl.dot(r2_left, r2_right)`
  Candidate: L132: `r2_value = tl.where(((r2_z / $(2048)) % $(12288)) < $(6144), tl.load($(candidate_vmul_ptr) + ((((((r2_z / $(2048)) % $(12288)) - $(0)) % $(6144)) * $(2048)) + (r2_z % $(2048))), dtype=tl.bfloat16), tl.load($(candidate_vm…`
- Original: L53: `r3_right = tl.load($(vmul_1_ptr) + (((r3_col[None, :] % $(6144)) * $(2048)) + (r3_lane[:, None] % $(2048))), dtype=tl.bfloat16)`
  Candidate: L140: `r3_right = tl.load($(candidate_vcat_ptr) + (((r3_col[None, :] % $(12288)) * $(2048)) + (r3_lane[:, None] % $(2048))), dtype=tl.bfloat16)`
- Original: L58: `r4_value = tl.load($(vmm_ptr) + ((((r4_z / $(786432)) % $(2)) * $(786432)) + (((r4_z / $(6144)) % $(128)) * $(6144)) + (r4_z % $(6144))), dtype=tl.bfloat16)`
  Candidate: L145: `r4_value = tl.load($(candidate_vmm_ptr) + ((((r4_z / $(786432)) % $(2)) * $(1572864)) + (((r4_z / $(6144)) % $(128)) * $(12288)) + (r4_z % $(6144))), dtype=tl.bfloat16)`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.dot: 3 → 2；tl.where: 0 → 1。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未建立整表 rounding 在界内数据上区分新 dot 或 epilogue 的安全执行见证；单个算术差异不能代替整个公开 Pair 的证据。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
