# local_fused_permute_dprobs — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

该题比较索引选择、边界/掩码或数据搬移的不同实现；若有 BF16/FP32 组合、重复 scatter/累加，须保留其实际顺序。

缺少在 IO.FP.admissible 指定的离散 metadata 上，对 original 与 candidate 的 gather/scatter、边界和重复索引逐地址对应的证明；对不同零/一填充、额外/删去的 .to 或多次累加，还要证明实际 BF16/FP32 round-trip、zero 值、mask 选中值和同精度归约顺序一致。若只有索引改写，这个缺口是结构性的，不是新数值规则。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L83: `r4_rank = r4_rank + tl.where(((tl.load($(vscatter_ptr) + (((r4_other % $(256)) * $(128)) + ((r4_other / $(256)) % $(128))), dtype=tl.int1) & (~r4_row_values)) | (((tl.load($(vscatter_ptr) + (((r4_other % $(256)) * $(128)…`
  Candidate: L198: `r4_value = tl.where(tl.load($(candidate_vscatter_ptr) + ((((r4_z / $(128)) % $(256)) * $(128)) + (r4_z % $(128))), dtype=tl.int1), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))`
- Original: L94: `r5_rank = r5_rank + tl.where(((tl.load($(vscatter_ptr) + (((r5_other % $(256)) * $(128)) + ((r5_other / $(256)) % $(128))), dtype=tl.int1) & (~r5_row_values)) | (((tl.load($(vscatter_ptr) + (((r5_other % $(256)) * $(128)…`
  Candidate: L202: `r5_value = (tl.load($(candidate_vto_copy_4_ptr) + ((((r5_z / $(128)) % $(256)) * $(128)) + (r5_z % $(128))), dtype=tl.int64) != tl.full([], $(0), dtype=tl.int64))`
- Original: L106: `r6_value = tl.where(tl.load($(vsort_index_ptr) + (r6_lane % $(32768)), dtype=tl.int64) == r6_z, r6_value + tl.load($(vto_copy_3_ptr) + (r6_lane % $(1536)), dtype=tl.bfloat16), r6_value)`
  Candidate: L206: `r6_value = tl.where(tl.load($(candidate_vto_copy_5_ptr) + ((((r6_z / $(128)) % $(256)) * $(128)) + (r6_z % $(128))), dtype=tl.int1), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))`

源码中操作出现次数不同（只是定位差异的线索，不是动态执行次数）：tl.sum: 4 → 2；tl.where: 6 → 12；tl.cast: 10 → 8；.to(tl.bfloat16): 2 → 4。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

未构造合法 metadata 下两边安全执行而输出不同的整表见证。不能取伪造索引/越界输入或直接沿用旧 word 结果。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
