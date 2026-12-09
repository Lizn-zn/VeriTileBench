# local_triton_router_cast_a7b — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

original 把 BF16 activation 和已缩放的 BF16 权重显式 widen/store 到 FP32 scratch 后做 FP32 dot；candidate 直接做 BF16 dot。

缺少 BF16 widening + FP32 dot 与直接 BF16 dot 的逐输出舍入相容性，包含 source cast、FP32-tagged load、dot 输入格式/精度及累加计划。MMA-ADD-ZERO 只约束零累积，不保证两种 dtype 的 tensor-core 操作相同。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L29: `r1_value = tl.load($(input0_ptr) + ((((r1_z / $(3328)) % $(128)) * $(3328)) + (r1_z % $(3328))), dtype=tl.bfloat16)`
  Candidate: L71: `r1_value = tl.dot(r1_left, r1_right)`
- Original: L43: `r3_value = tl.dot(r3_left, r3_right)`
  Candidate: L73: `tl.store($(candidate_vmm_ptr) + ((r1_row[:, None] * $(384)) + r1_col[None, :]), r1_value)`
- Original: L47: `value = tl.load($(vmm_ptr) + ((((z / $(384)) % $(128)) * $(384)) + (z % $(384))), dtype=tl.float32)`
  Candidate: L75: `value = tl.load($(candidate_vmm_ptr) + ((((z / $(384)) % $(128)) * $(384)) + (z % $(384))), dtype=tl.float32)`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：.to(tl.float32): 3 → 1。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未构造整表 rounding 和界内输入，使相同权重/激活走两种 dot 计算后产生不等的公开 FP32 输出。旧 software dot 模型不能直接升级为公共反证。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
