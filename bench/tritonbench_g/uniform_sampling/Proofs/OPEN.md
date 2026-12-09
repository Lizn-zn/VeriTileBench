# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.UniformSampling.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中 `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pid 为自由参数，两侧只启动该 pid 的一个 program（与旧 IO 一致）；无输入，输出为该 program 的四行掩码输出；admissible 保留旧定理的 N>0、B∈{512,1024}、pid 在 grid 内与 seed/offset 为 i64 的条件。旧定理关于代数 FMA 原语的条件属于代数，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意带融合 FMA 原语的代数下证明两份单 program 程序等价。
- **证明路线：** of_one_program_on 保留选定 pid/seed/offset ABI、四行掩码和 FMA；rounded FMA 指令存在性由定义得到，复用 KernelPublic.equivalent。未声称 GPU 实测。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs` 采用标准公理子集；没有新增数值规则或公开假设。没有 GPU 加速计时。
