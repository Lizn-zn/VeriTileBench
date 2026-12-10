# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormLiger.Kernel.RoundedFP

- **结论：前向、反向均证明等价。** `RoundedFP.equivalenceForward` 和 `RoundedFP.equivalenceBackward` 直接证明原有公开题面。
- **证明路线：** 用真实 `M.reduceSum` 选取 Legacy 的 sum primitive。不能把旧 `withSum` 后端整体认成 rounded backend（它还改写了未被本题调用的 typed FP32 归约）；在 `RoundedBackend.lean` 逐段核对实际前向指令、backward prelude/body/postlude 的执行与 trace safety，并由公共 `rangeInt_backend_congruence` 和 `append_backend_congruence` 覆盖任意循环次数、实际后继状态以及两个候选。
- **关键连接：** Legacy `LayerIO.ProgramPair.forward/backward` 提供成功、安全、完整 typed memory 比较及外部 frame； `RoundedKernelPair.of_one_program` 迁移到 unchanged public IO，保留真实 pid、初始寄存器与其他 launch 数据。
- **范围与依据：** 仍各自仅比较一个自由 pid 的 program，保留所有合法别名、空循环及掩码；不把它当作完整 host grid。两个 `legal_inputs_*` 给出非空合法标准输入及整表准入舍入见证。无新增数值规则；未提供 GPU 加速计时。
- **公理：** 两个公开等价与两个输入见证均使用 `#axiomsClean`；只允许标准公理集。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pid 为自由参数，前向与反向各自只启动该 pid 的一个 program（与旧 IO 一致）；无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与任意求和原语下证明前向、反向两对单 program 程序等价。
