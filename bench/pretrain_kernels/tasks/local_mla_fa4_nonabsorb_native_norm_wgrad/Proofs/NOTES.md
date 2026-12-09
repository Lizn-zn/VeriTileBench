# local_mla_fa4_nonabsorb_native_norm_wgrad — 未解决（数值/证明条件待闭合）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

规范化的实际源码把 epsilon 0.000001 替换为 0.0000009999999974752427；前向/部分 MLA 还交换归一化值与权重的乘法顺序。

缺少实际 literal slot 中两个常量经 r.round none p .real 后相等的引理，以及交换乘法时实际中间值的 finite guard。FP32 MUL-COMMUTE 不能使两个不同的实数 literal 在每个可接受 rounding 中自动相等；StandardInputs 也不限制这两个常量。随后要连接相同的归约、rsqrt 及输出写回。

实际源码差异（[Kernels.lean](../Kernels.lean)，行号为本次检查快照，长式节选；按文本差异定位，不表示两个所列站点已证明对应）：

- Original: L235: `r20_value = (tl.load($(vmean_ptr) + ((((r20_z / $(128)) % $(2)) * $(128)) + (r20_z % $(128))), dtype=tl.float32) + 0.000001)`
  Candidate: L1072: `r20_value = (tl.load($(candidate_vmean_ptr) + ((((r20_z / $(128)) % $(2)) * $(128)) + (r20_z % $(128))), dtype=tl.float32) + 0.0000009999999974752427)`
- Original: L250: `r23_value = (tl.cast(tl.load($(vto_copy_1_ptr) + (r23_z % $(256)), dtype=tl.bfloat16), tl.float32) * tl.load($(vmul_7_ptr) + ((((r23_z / $(32768)) % $(2)) * $(32768)) + (((r23_z / $(256)) % $(128)) * $(256)) + (r23_z % $…`
  Candidate: L1087: `r23_value = (tl.load($(candidate_vmul_7_ptr) + ((((r23_z / $(32768)) % $(2)) * $(32768)) + (((r23_z / $(256)) % $(128)) * $(256)) + (r23_z % $(256))), dtype=tl.float32) * tl.cast(tl.load($(candidate_vto_copy_1_ptr) + (r2…`
- Original: L292: `r30_value = (tl.load($(vmean_1_ptr) + ((((r30_z / $(128)) % $(2)) * $(128)) + (r30_z % $(128))), dtype=tl.float32) + 0.000001)`
  Candidate: L1129: `r30_value = (tl.load($(candidate_vmean_1_ptr) + ((((r30_z / $(128)) % $(2)) * $(128)) + (r30_z % $(128))), dtype=tl.float32) + 0.0000009999999974752427)`

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

两个常量在特定舍入下可能相等，而整表约束没有直接规定其 literal 相等。若要反证，须让差异传到公开输出，而非被后续 cast/舍入抵消；未完成整表见证。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
