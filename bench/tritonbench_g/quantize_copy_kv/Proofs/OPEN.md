# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP

- **结论：仍 OPEN；实际公开域的 partial 转换失败已形式化。** 原 [FPEquiv.lean](../FPEquiv.lean) 未改，没有登记无条件等价或强反证。
- **原范围：** 完整 token grid，destination metadata、FP32 input、INT8 输出代码和 FP16 scale，原正 width、覆盖 heads、唯一 destination 以及 metadata 条件保持不变。candidate 仍仅交换一处整数地址乘法，未提供 GPU 加速计时。
- **复用旧证明：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 的 `kernel_equiv` 及旧 `KernelNativeProfile.conversion_callback` 通过 `PtxSigned.signedByte` 为每个浮点输入提供 total signed-byte 转换；这不能保证当前 `RoundedKernelPair` 真正 partial 的 `floatToInt` 成功。旧源码、旧模型和证明原文保留。
- **具体合法缺口：** [RoundedUnderflowFailure.lean](RoundedUnderflowFailure.lean) 的 `legal_underflow_failure` 使用一个 token、一个 head、一列、destination=0，FP32 非零输入 2^(-30)。该值在标准界 2^15 内并且实际 FP32 load 精确。对整表 `nearestExactSingle_admitsTable`，最大绝对值仍为非零 2^(-30)，除以 127 后实际 FP16 cast 落在半个最小次正规间距以下，round-to-nearest-even 为 0（共享 `nearestIn_eq_zero_of_half_spacing`）。源的 `where(maximum==0,1,data_scale)` 只检查最大值是否为 0，故非零行的分母仍为 0；真实 FP32 除法产生 +Inf，后续 int8 partial 转换失败。证明保留两侧原始 cast、mask、reduction/比较和 guard，仅逐项重放实际源。
- **合法 IO / 真实运行：** 该定理证明原 admissible、StandardInputs、InBounds、InputCells、两侧实际允许 Serialization，且两个真实 `runSchedule` 结果均为 none。不是对修改后模型或替代程序的反例。当前公开保证缺少非零行的量化 scale 转换和最终 int8 转换定义域条件。相同执行失败不满足强反证要求，故不记作 refutation，也不擅加数值假设。
- **公理：** 共享最近舍入下溢引理、实际源失败以及合法输入/序列化证据均附 `#axiomsClean`，只允许标准基底。
