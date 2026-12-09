# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Examples.AdamUpdateGridLaunch.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **缺口：** 缺少从 StandardInputs、标量参数及整张表严密推出动量更新两操作数的 finite guard 的引理；还需建立原地写回和同一 frame 的安全执行。旧证明仅处理局部 guarded rewrite。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)，直接引用现有两份 kernel；只比较标准 Pair 的 pid=0 单次 launch。若原规格包含全 grid，单次 launch 结论不代表完整 grid。
- **关键接口：** `RoundedKernelPair.equiv_iff`、`Pair.EquivalentFor`、`StandardInputs`、`AdmitsTable`（含 MMA-ADD-ZERO）。没有新定理或公理。

