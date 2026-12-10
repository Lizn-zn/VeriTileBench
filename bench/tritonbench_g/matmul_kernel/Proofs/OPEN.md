# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulKernel.RoundedFP

- **结论：证明完整二维 grid 等价。** `RoundedFP.equivalence` 直接证明现有公开题面，两份程序各自选择完整 grid 的任意 serialization。
- **证明路线：** `RoundedBackend.lean` 将旧 `DotAcc.apply` 实例化为当前 rounded backend 的真实、带 live accumulator 的 `dotAcc`。不假设该接口对任意精度/选项都能执行；`good_rounded` 仅证明本题真实 `some .fp32 / real / default dot options` 的调用总能返回。实际 prefix、loop body、epilogue 逐段核对，`range_backend_congruence` 迁移任意 K-loop 长度、执行失败与访问安全。
- **完整网格与 frame：** 复用 `KernelSource.order_correct`（任意合法顺序；A/B 保持不变，输出 owner 与 C 地址分离）、`PublicIO.schedule_safe` 以及 `Pair.kernel_equal/kernel_safe_equal`（实际 K 尾部 mask 算术及两侧 trace）。独立恢复两侧 pid 列表后由 `of_strict_launches_on` 组装完整输出 cell、安全成功和外部 frame。FP16 narrowing 和 FP32 widening 保持原样。
- **范围与公理：** 现有 `Config.Valid`、两维 grid 和 strided A/B/C IO 不变；`legal_inputs` 给出合法非空标准输入及整表准入舍入。无新增数值规则，未提供 GPU 加速计时。结论和见证均用 `#axiomsClean`。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整二维 grid 上以任意顺序启动所有 program；IO 为 A、B 输入与 C 输出（按配置步长）；admissible 保留旧定理的配置合法性条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与任意 dot 累加后端下证明两份完整 grid 程序等价。
