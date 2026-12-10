# 结论：证明等价

公开 `equivalence` 证明不变的 [公开题面](../FPEquiv.lean) 的完整已登记 host chunk 序列，包含 query/non-query、全部 active lanes、整数码和 scale 两个输出及 exterior frame。Legacy 原样保留。每个公开 chunk 已专门实例化为 singleton launch，故任意允许的 serialization 都恢复同一完整序列；这里没有替换成只执行 pid=0 的窗口，也没有宣称这些 chunk 可任意交换。

- `RoundedHalfSigns.half_signs` 从整表 MUL-ONE、舍入结果所属 fp32 grid 与 odd symmetry 证明实际符号乘法与提前折叠的常数相等，**不**假定两个字面量恰好等于实数 0.5/1。
- `RoundedNumeric.clip_small`、`biased_small` 验证实际 max/min 和 FP32 舍入，含 NaN 与两种 infinity；有限 clipped 值的绝对值至多 127.01，biased 严格小于 128；`trunc8_defined` 证明对应截断 INT8 操作确实返回值，不用默认 0 掩盖转换失败。
- `RoundedSteps`、`RoundedPrecast`、`RoundedExecution` 逐句复用 Legacy BiasFold 和 Revision002 的运行证明；转换位置使用已证数值界连接到实际 partial conversion。
- `RoundedSafetyParts` 与 `RoundedSafety` 核对原始 source 以及候选实际 load/store/分支和 mask 的 trace；`RoundedGrid.complete` 复用 RawKernel.complete 及 QuantizationIO.frame，证明完整序列成功且具有相同终态、公开 IO 观察及 frame。
- `RoundedWitness.legal_inputs` 给出非空 width=1、blockRows=1、一个合法 launch 的标准输入及整张表的 nearestExactSingle 舍入见证。各定理以 `#axiomsClean` 审计，仅允许 standard base。
- 未提供 GPU 加速计时；本结果不是硬件逐位实验或性能结论。
