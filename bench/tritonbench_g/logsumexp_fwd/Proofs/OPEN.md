# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 中 `specification equivalence` 证明 [公开题面](../FPEquiv.lean) 的 original 与优化 candidate。
- **证明路线：** 保留 [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，复用 `Source.row_exec` 及旧 RawKernel 的 block 写入唯一性、scatter 顺序读回、frame 和安全证明。使用实际 rounded backend（真实 precision、FP32 load 与 max/sum reduction plans），实际未缩放候选删除重复 mask 恢复的前提 `fp32Load negInf = negInf` 由现有舍入模型定义直接证明，而非新增规则；有 scale 的源码分支保留全部运算。通过 `serialization_mapped` 保留每个 row/block ID 和 runtime scale 参数，再用 `of_strict_launches_on` 证明两侧独立任意完整 grid 顺序的实际执行、安全、所有 scratch 输出及 frame。
- **范围：** 公开原有 Geometry 的 block>0 条件、所有行和 block，含空 grid；无额外输入、数值及调度条件。
- **非空性、公理：** `legal_inputs` 构造承认整表的舍入和合法 StandardInputs/IO 初始化；两个定理附 `#axiomsClean`。
- **证据范围：** 这是规则集下的形式化等价，不代表真实硬件逐位测试或性能结果；未提供 GPU 加速计时。
