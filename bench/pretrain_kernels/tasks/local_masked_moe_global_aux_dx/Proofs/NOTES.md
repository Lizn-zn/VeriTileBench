# local_masked_moe_global_aux_dx — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

该题比较 routing/筛选、归一化、加权或梯度的实际路径，可能涉及浮点比较与离散索引/掩码。

缺少实际 score/normalizer/gate operands 的数值对应及比较、tie/NaN、选取路由的同一致性证明。若跨 BF16/FP32 storage、sigmoid/SwiGLU 或归约，须核对同舍入中间值及非零/有限适用域；若仅路由索引，需逐地址验证 IO.FP.admissible、重复更新顺序和安全，而不应额外假设数值规律。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L327: `r37_value = (tl.load($(vsum_2_ptr) + r37_z, dtype=tl.int64) + tl.load($(vsum_8_ptr) + r37_z, dtype=tl.int64))`
  Candidate: L842: `r37_value = tl.maximum(tl.load($(candidate_vfloor_divide_2_ptr) + $(0), dtype=tl.int64), tl.full([], $(1), dtype=tl.int64))`
- Original: L346: `r41_value = tl.maximum(tl.load($(vfloor_divide_3_ptr) + $(0), dtype=tl.int64), tl.full([], $(1), dtype=tl.int64))`
  Candidate: L861: `r41_value = tl.maximum(tl.load($(candidate_vfloor_divide_3_ptr) + $(0), dtype=tl.int64), tl.full([], $(1), dtype=tl.int64))`
- Original: L350: `r42_value = (tl.toReal(tl.load($(vmul_9_ptr) + $(0), dtype=tl.int64)) / tl.toReal(tl.load($(vclamp_min_2_ptr) + $(0), dtype=tl.int64)))`
  Candidate: L866: `r42_value = tl.sum(tl.load($(candidate_vmul_8_ptr) + ((r42_lane[None, :] * $(16)) + r42_z[:, None]), dtype=tl.float32), axis=1)`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.sum: 9 → 18；tl.sigmoid: 2 → 4；tl.where: 12 → 24；tl.cast: 16 → 30；.to(tl.bfloat16): 1 → 2；.to(tl.float32): 35 → 67。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [WitnessMath.lean](FP/WitnessMath.lean)：`VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.WitnessMath.witness_word`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

未构造整表 rounding、合法离散路由 metadata、所有浮点输入在标准界内、两边都成功且输出不同的完整证据。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
