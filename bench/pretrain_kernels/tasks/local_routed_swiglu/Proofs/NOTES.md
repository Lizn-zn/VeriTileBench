# local_routed_swiglu — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

该题比较 routing/筛选、归一化、加权或梯度的实际路径，可能涉及浮点比较与离散索引/掩码。

缺少实际 score/normalizer/gate operands 的数值对应及比较、tie/NaN、选取路由的同一致性证明。若跨 BF16/FP32 storage、sigmoid/SwiGLU 或归约，须核对同舍入中间值及非零/有限适用域；若仅路由索引，需逐地址验证 IO.FP.admissible、重复更新顺序和安全，而不应额外假设数值规律。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L26: `r0_value = tl.load($(input0_ptr) + ((((r0_z / $(640)) % $(256)) * $(1280)) + (r0_z % $(640))), dtype=tl.bfloat16)`
  Candidate: L73: `r0_value = (tl.load($(input0_ptr) + ((((r0_z / $(640)) % $(256)) * $(1280)) + (r0_z % $(640))), dtype=tl.bfloat16) * tl.sigmoid(tl.load($(input0_ptr) + ((((r0_z / $(640)) % $(256)) * $(1280)) + (r0_z % $(640))), dtype=tl…`
- Original: L31: `r1_value = (tl.load($(vto_copy_ptr) + ((((r1_z / $(640)) % $(256)) * $(640)) + (r1_z % $(640))), dtype=tl.float32) * tl.sigmoid(tl.load($(vto_copy_ptr) + ((((r1_z / $(640)) % $(256)) * $(640)) + (r1_z % $(640))), dtype=t…`
  Candidate: L78: `r1_value = (tl.load($(candidate_vsilu_ptr) + ((((r1_z / $(640)) % $(256)) * $(640)) + (r1_z % $(640))), dtype=tl.bfloat16) * tl.load($(input0_ptr) + ((((r1_z / $(640)) % $(256)) * $(1280)) + (r1_z % $(640)) + $(640)), dt…`
- Original: L36: `r2_value = tl.load($(input0_ptr) + ((((r2_z / $(640)) % $(256)) * $(1280)) + (r2_z % $(640)) + $(640)), dtype=tl.bfloat16)`
  Candidate: L83: `r2_value = (tl.load($(candidate_vmul_ptr) + ((((r2_z / $(640)) % $(256)) * $(640)) + (r2_z % $(640))), dtype=tl.bfloat16) * tl.load($(input1_ptr) + ((r2_z / $(640)) % $(256)), dtype=tl.bfloat16))`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：.to(tl.bfloat16): 2 → 3；.to(tl.float32): 4 → 0。

## 现有条件结果/辅助证明

源码中找到以下现有模型或见证声明，作为后续连接线索（本轮未单独重编这些旧模块；不登记为 public proof）：

- [Witness.lean](FP/Witness.lean)：`VeriTile.Triton.FP.RoutedSwiGLU.witness_outputs`，结果节选：`left.mem "out" 0=Cell.mk .bf16 (.bf (expected Bool.false)) ∧ right.mem "out" 0=Cell.mk .bf16 (.bf (expected Bool.true))`；文件已有该声明的 axiom 检查命令。

## 为什么没有无条件反例

未构造整表 rounding、合法离散路由 metadata、所有浮点输入在标准界内、两边都成功且输出不同的完整证据。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
