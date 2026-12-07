# local_masked_moe_seq_aux_dx — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

该题比较 routing/筛选、归一化、加权或梯度的实际路径，可能涉及浮点比较与离散索引/掩码。

缺少实际 score/normalizer/gate operands 的数值对应及比较、tie/NaN、选取路由的同一致性证明。若跨 BF16/FP32 storage、sigmoid/SwiGLU 或归约，须核对同舍入中间值及非零/有限适用域；若仅路由索引，需逐地址验证 IO.FP.admissible、重复更新顺序和安全，而不应额外假设数值规律。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: （该侧没有对应语句）
  Candidate: L535: `r18_value = tl.sum(tl.load($(candidate_vmul_1_ptr) + ((((r18_z[:, None] / $(16)) % $(4)) * $(128)) + (r18_lane[None, :] * $(16)) + (r18_z[:, None] % $(16))), dtype=tl.float32), axis=1)`
- Original: L199: `r21_value = tl.maximum(tl.load($(vdiv_1_ptr) + r21_z, dtype=tl.float64), tl.cast(1.0, tl.float64))`
  Candidate: L853: `r21_value = tl.maximum(tl.load($(vdiv_1_ptr) + r21_z, dtype=tl.float64), tl.cast(1.0, tl.float64))`
- Original: L230: `r27_value = tl.sum(tl.load($(vmul_ptr) + ((((((r27_lane[None, :] * $(64)) + r27_z[:, None]) / $(16)) % $(4)) * $(128)) + (r27_lane[None, :] * $(16)) + (((r27_lane[None, :] * $(64)) + r27_z[:, None]) % $(16))), dtype=tl.f…`
  Candidate: L884: `r27_value = tl.sum(tl.load($(vmul_ptr) + ((((((r27_lane[None, :] * $(64)) + r27_z[:, None]) / $(16)) % $(4)) * $(128)) + (r27_lane[None, :] * $(16)) + (((r27_lane[None, :] * $(64)) + r27_z[:, None]) % $(16))), dtype=tl.f…`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.sum: 6 → 13；tl.sigmoid: 1 → 2；tl.where: 7 → 14；tl.cast: 11 → 18；.to(tl.bfloat16): 1 → 2；.to(tl.float32): 27 → 54。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [WitnessExecution.lean](FP/WitnessExecution.lean)：`VeriTile.Triton.FP.MaskedSeqAuxBackward.Tail.witness_runs`，结果节选：`left.mem "out" 384 = Cell.mk .bf16 (store16 (FP.Value.ofBits .bf16 0x0000)) ∧ right.mem "out" 384 = Cell.mk .bf16 (store16 (FP.Value.ofBits .bf16 0x3191))`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

未构造整表 rounding、合法离散路由 metadata、所有浮点输入在标准界内、两边都成功且输出不同的完整证据。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
