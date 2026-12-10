# 已证明：完整 mixed sparse attention grid

- **结论：等价。** `equivalence` 直接证明不变的 [FPEquiv.lean](../FPEquiv.lean) 中 `original c caps ≡[R] candidate c caps`，覆盖 FP16/BF16 storage、任意两侧独立 CTA serialization、稀疏 block 和 column 循环、条件/early return、原容量约束、完整输出和 frame。
- 原 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 完好保留。`RoundedBackend.backend_same` 将旧泛型 `Source.Dot` 后端**完整**实例化为 actual RoundedExt：两种窄输入的 typed dot 都取同一真实 shared plans，精度和全部 DotOptions 保持一致。旧 `FusedMask.execution_equal` / `safety_equal` 对任何 backend 的局部融合仍可复用。
- `RoundedArrays.within` 连接实际 exact-cell 读值与公开容量内输入；`RoundedFootprint.metadata_eq` / `reads_eq` 证明动态 gather 足迹完全由已覆盖的元数据决定，未要求容量外任意内存等于 `ArrayIO.extend` 的默认值。`RoundedPublicDomain` 从原 admissible + InBounds 推出旧 IO 的完整安全条件，而不新增数值假设。
- `RoundedPublic.complete` 复用 `KernelIO.whole` 每个排列的完整结果和安全，借助 serialization_mapped 将两侧各自的实际调用对应到旧 schedule；对 H=0 或 T=0 的公开合法空 grid 单独处理。使用同一初态的共同输出及外部 frame，不只证明同序执行。
- `RoundedWitness.legal_inputs` 构造一个非空 grid、有活动输出、合法整表与 StandardInputs 的具体见证。所有 headline 及主要桥接引理经 `#axiomsClean`，只依赖标准公理；没有修改数值规则。

Candidate 为合并 FP32 zero-mask 局部赋值；未提供 GPU 加速计时，不声称 GPU 实测优化。
