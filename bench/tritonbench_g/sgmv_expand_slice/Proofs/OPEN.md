# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP

- **结论：等价。** [FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence` 直接证明根目录公开原版与候选 `≡[R]`，对任意 `R : Rules`。没有增加数值条件或修改公开 IO、admissible、source、Legacy。
- **范围（保留原范围）：** 完整 grid：每个 segment 一次 launch，按 segment 顺序串行（segment 可在输出上重叠，旧调度同样按 batch 顺序），launch 内为该 segment 的全部 tile program，使用原 pid/numPids。ABI FP32/FP16/FP32，三种元数据宽度与 ADD_INPUTS 任意；IO 为旧 IO 六个输入及完整输出窗口（含 segment 外的格）。公开元数据域、私有区域、维度匹配、segment 适配、容量与连续布局条件全部保留。无 segment/空列/跳过 segment 的调度亦覆盖。
- **实际候选：** 仅复用已计算的 tile offsets，未提供 GPU 加速计时；不视为 GPU 实测优化。
- **Legacy：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 完整保留。复用 `IndexPair.schedule_pair`、`PublicIO.schedule_safe_frame`、`SourceGrid.run_pids`、`SourceMemory.a_values/b_values`、`GridFold.fold_once`。
- **数值连接：** [RoundedDotBridge.lean](RoundedDotBridge.lean) 用实际 rounded backend、同一 live FP32 carry 的 typed FP16 dotAcc 及同一 accumulation plans，`dot_support`、`body_run`、`body_safe` 证明实际局部 callback 与旧 total adapter 一致，不假定任意未使用的 dot 参数支持。[RoundedKernelBridge.lean](RoundedKernelBridge.lean) 分解实际 guard、整数循环、prefix/suffix，用共享 `rangeInt_backend_congruence` 证明 `original_congr`、`candidate_congr`，连接两边实际源码的完整执行和 TraceSafe；不是用 native 图替换真实 source。
- **完整序列化与 IO：** [RoundedSerialization.lean](RoundedSerialization.lean) 的 `public_launches`、`serial` 恢复每个 segment 内的实际合法排列（保留外层 segment 顺序）。[RoundedValueLaw.lean](RoundedValueLaw.lean) 的 `value_law` 保留 FP16 narrowing、实际旧输出 FP32 load、cast 与加法，得到任一 tile 的完整数学执行关系。[RoundedOrderedResult.lean](RoundedOrderedResult.lean) 的 `ordered_result` 用 `GridFold.fold_once` 与唯一 owner 组合任意 segment 内顺序，同时保留跨 segment 叠加/覆盖顺序。[RoundedTypedCells.lean](RoundedTypedCells.lean) 的 `typed_schedule` 从精确公开 input cells 保持全部结果 storage tags，避免只比较 decoded-read 值。[RoundedGrid.lean](RoundedGrid.lean) 组合真实成功执行、独立两侧序列化、安全、完整 outputCell 与原 frame。
- **非空真：** [RoundedWitness.lean](RoundedWitness.lean) 的 `legal_inputs` 给出整表 `nearestExactSingle`、标准界合法输入、非空 active segment/真实 CTA、精确输入 cells 及内存 bounds。
- **公理：** 所有关键引理及公开 `equivalence` 附 `#axiomsClean`，仅标准基底。没有新增公理、规则表条目或 GPU 证据。
