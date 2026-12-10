# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.KernelOnly.RoundedFP

- **结论：证明完整 grid 等价。** `RoundedFP.equivalence` 直接证明现有公开题面，覆盖 FP16 与 E4M3 两种实际 storage。
- **证明路线：** Legacy 的 native Word headline 下方包含任意代数的 `grid_order_correct` 和 `PrimitiveLaws`。选择真实 rounded backend 的 typed `dotAcc` 并逐字段证明旧 adapter 不改变后端（两个窄输入格式下的合法 dot 语义始终有定义）。直接由现有 `dotEntry` 和 plans 构造 `Numerics`，逐项证明 initial/load zero、dot accumulation、output cast 的局部连接；不把两个 cast 合并或重排。
- **完整网格：** `serialization_mapped` 恢复两侧各自独立的 pid 排列；复用 `PublicIO.schedule_safe/schedule_eq`、`grid_order_correct`、`Pair.schedule_run/schedule_safe`，覆盖每个实际程序的输出 cell、成功、安全与外部 frame。原 candidate 只改变分组整数 shift。
- **范围及公理：** 公开 A/B/C IO、C 与 A/B 分离、实际 grid 配置、两种 dtype 不变；`legal_inputs` 给出非空标准输入及整表准入舍入见证。两个公开证明结果使用 `#axiomsClean`；未添加数值规则，未提供 GPU 加速计时。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 为按原步长读取的 A、B 与输出 C（FP16 或 E4M3 存储）；admissible 保留旧定理的输出分离条件（旧定理的 grid 排列 Perm 假设由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 字代数与给定指令下证明两份完整 grid 程序等价。
