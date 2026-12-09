# local_fused_hc_head_dx_hc8 — 未解决（结构证明缺口）

## 公开题目

[FPEquiv.lean](../FPEquiv.lean) 中的 equivalenceProblem R 仍为 original ≡[R] candidate；两边使用原有 Kernels.original/candidate 和 IO.FP.io/admissible。当前没有公开 equivalence 或 inequivalence。

## 缺口

两边在逐句保持公开输入、输出 region、索引、计算精度和运算顺序的情况下，仅重新命名私有 scratch。没有发现需要新增的数值等式；这是结构证明尚未连接的题。

缺少逐阶段 ReadsAgree 关系（等价的 scratch 读窗口），以及由原始 IO 的 bounds 得到每阶段 TraceSafe、终止与外部 frame 的推导。若有 dot，须用 Lean 核对相同输入 tile、精度与计划。

源码检查：168 行 kernel 体，31 个依首次出现规范化的非公开 region；两个规范化后的语句列表逐字一致。这个检查不是 Lean 证明。

可复用 bench/support/FP/DenseRoundtrip.lean 的 dense_read / dense_frame 和 bench/pretrain_kernels/tasks/local_mla_fa4_nonabsorb_native_norm_fwd/Proofs/FP/MemoryPairs.lean 的 ReadsAgree / prepend，逐阶段连接原 IO。不能沿用固定 Word 后端的结论作为任意 rounded-real backend 的定理。

## 现有条件结果/辅助证明

未找到可直接针对当前整个 RoundedKernelPair 及标准输入合同使用的条件定理。已有 Proofs/ 辅助代码须先接到相应源程序的执行与 IO。

## 为什么没有无条件反例

目前没有不同输出的整表见证；纯重命名预期保持结果，但仍须证明所有读都由相应输入或先前写入的 scratch 提供，不能靠源码字符串相等或自比较登记定理。

没有将本次源码检查、既有 word 模型或数值推测写成 GPU 实测。未添加公理或规则；结论保留。
