# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明不变的 [公开入口](../FPEquiv.lean) `original c ≡[R] candidate c`。旧 `LegacyFPEquiv.lean` 原样保留；沿用公开 `nativeConfig c` 的 scale 绑定和既定 Config，不增加数值条件。

- `RoundedPrefixSteps`、`RoundedBodySteps`、`RoundedPostSteps`、`RoundedStoreSteps` 逐一连接实际入口 12 条、循环体 12 条、循环后 17 条及最后 3 条语句。实际内循环 h/dh 使用显式 FP32 cast slot，循环后及 store 使用未标注的 FP32 cast slot；不假定两者相等。
- `RoundedMixedModel` 用阶段专用模型与 `Compatible` / `context_compatible` 传递实际计算后的 carry，复用 Legacy 的独立 recurrence 和原有模型接口；任意舍入以及 dot/reduction plans，保留 TF32、计算顺序与所有转换。
- `RoundedConnection` 组合完整实际源执行及安全；`RoundedMixedTile`、`RoundedMixedGrid` 和 `RoundedGrid:complete` 证明完整 grid 的两个独立合法 serialization 都安全成功、Q/K/G 三个输出 exact tagged cells（.fp32/.fp32/.real）一致及 frame。
- `RoundedWitness:legal_inputs` 提供非空合法配置及标准域、完整规则表模型下的输入见证。主定理及关键引理均接受 `#axiomsClean`。

**范围：** 保留公开选定 scale 槽位、原 kernel 和 candidate、完整 grid 及现有输入/输出约束。未提供 GPU 加速计时，不宣称 GPU 实测或速度优势。
