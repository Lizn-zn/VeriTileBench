# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TokenAttnReduceVGridYChecked.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 为有符号长度/起点/请求与 token 表、概率、value 和输出行；admissible 保留旧定理的区域分离、写地址唯一与长度条件（旧定理的工作顺序 Perm 假设由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生归约树代数下证明两份完整 grid 程序等价。
- **证明路线：** 证明 Legacy 的 typed SumPrimitive 适配器在实际 RoundedKernelPair.backend 上等于原 backend 本身（使用其原有 reduceSumTyped），复用 Interface.implements 在独立任意完整 grid 排列上的精确 typed 结果及 AffineEquivalence 的安全/执行迁移。保持原区域分离、散写唯一、全部 signed metadata。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；无 GPU 加速计时。
