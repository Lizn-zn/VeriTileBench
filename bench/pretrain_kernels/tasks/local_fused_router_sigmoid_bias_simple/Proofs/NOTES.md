# local_fused_router_sigmoid_bias_simple — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

该题比较 routing/筛选、归一化、加权或梯度的实际路径，可能涉及浮点比较与离散索引/掩码。

缺少实际 score/normalizer/gate operands 的数值对应及比较、tie/NaN、选取路由的同一致性证明。若跨 BF16/FP32 storage、sigmoid/SwiGLU 或归约，须核对同舍入中间值及非零/有限适用域；若仅路由索引，需逐地址验证 IO.FP.admissible、重复更新顺序和安全，而不应额外假设数值规律。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: （该侧没有对应语句）
  Candidate: L203: `r3_value = tl.where(tl.load($(candidate_vremainder_ptr) + (r3_lane % $(8)), dtype=tl.int64) == r3_z, (0.05 + r3_lane * 0.004285714285714286), r3_value)`
- Original: L53: `r4_value = tl.where(tl.load($(vremainder_ptr) + (r4_lane % $(8)), dtype=tl.int64) == r4_z, (0.05 + r4_lane * 0.004285714285714286), r4_value)`
  Candidate: L339: `r4_value = tl.where(tl.load($(vremainder_ptr) + (r4_lane % $(8)), dtype=tl.int64) == r4_z, (0.05 + r4_lane * 0.004285714285714286), r4_value)`
- Original: L73: `r8_value = tl.where(tl.load($(visnan_ptr) + ((((r8_z / $(128)) % $(17)) * $(128)) + (r8_z % $(128))), dtype=tl.int1), tl.load($(literal_nan_ptr) + $(0), dtype=tl.float32), tl.load($(vadd_1_ptr) + ((((r8_z / $(128)) % $(1…`
  Candidate: L359: `r8_value = tl.where(tl.load($(visnan_ptr) + ((((r8_z / $(128)) % $(17)) * $(128)) + (r8_z % $(128))), dtype=tl.int1), tl.load($(literal_nan_ptr) + $(0), dtype=tl.float32), tl.load($(vadd_1_ptr) + ((((r8_z / $(128)) % $(1…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.sum: 3 → 6；tl.sigmoid: 1 → 2；tl.where: 5 → 9；tl.cast: 8 → 14；.to(tl.float32): 11 → 21。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未构造整表 rounding、合法离散路由 metadata、所有浮点输入在标准界内、两边都成功且输出不同的完整证据。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
