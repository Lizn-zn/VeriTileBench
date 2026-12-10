# 结论：已证明公开 RoundedKernelPair 等价

## VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP

- **公开结论：** [FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence`，对所有规则集 `R`、两种 `fp8` 选择以及现有公开参数成立；不增加数值条件。
- **范围：** [公开题面](../FPEquiv.lean) 原样保留。双方在完整矩形 grid 上独立选择允许的 program 序列；使用现有 IO、原 admissible（FP8 权重为有符号字节）、`StandardInputs` 和完整规则表。不是单次 pid=0 的结论。
- **旧证明：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 与 `ProgramPair` 原样保留；候选仅交换输出地址的整数运算。
- **后端连接：** [RoundedBackend.lean](RoundedBackend.lean)、[RoundedFragments.lean](RoundedFragments.lean) 对实际 prelude、loop、统计、旋转、store 逐段核实执行及 TraceSafe；`actualOps` 使用实际 typed cast precision 槽、E5 解码、原有 dot 和归约计划（包括分离的乘加和实际零填充）。[RoundedConnection.lean](RoundedConnection.lean) 的 `source_congr` 用共享 `rangeInt_backend_congruence`、`append_backend_congruence` 连接完整源码，既不把 FP16/E5 未标记精度改成 FP32，也不假设不同舍入槽一般等价。
- **完整 grid：** [RoundedGrid.lean](RoundedGrid.lean) `equivalence_of_backend` 使用已有地址/完整读写、逐 program 安全、`schedule_congruence`，连接独立任意合法顺序的实际运行、写回和 frame；`source_congr` 消除它的后端前提。
- **见证和公理：** [RoundedWitness.lean](RoundedWitness.lean) `legal_inputs` 使用承认整张规则表的实际舍入、非空 grid、合法 FP16 输入与 typed cells。新增结论包含 `#axiomsClean`；公理限标准基础。没有新增规则、修改精度或公开假设。
- **性能：** 候选是整数输出地址的仓库内改写，未提供 GPU 加速计时；本次只证明等价，不宣称 GPU 性能。
