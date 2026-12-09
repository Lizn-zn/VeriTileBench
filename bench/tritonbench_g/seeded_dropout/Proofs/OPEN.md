# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SeededDropout.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 中 `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pid 为自由参数，两侧只启动该 pid 的一个 program（与旧 IO 一致）；IO 为该 program 的 1024 通道掩码输入与输出 tile；admissible 保留旧定理的 n<2^31、pid 在 grid 内与 seed ABI 条件。旧定理关于代数比较端口的条件属于代数，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意带 FP32 比较端口的代数与空规则集下证明两份单 program 源码等价。
- **证明路线：** of_one_program_on 保留选定 pid 与 seed ABI；rounded compareLt none .real 的支持由定义得到，以 KernelPublic.equivalent 完成实际源码、完整 active 输出和 frame。未声称随机算法或 GPU 实测。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs` 采用标准公理子集；没有新增数值规则或公开假设。没有 GPU 加速计时。
