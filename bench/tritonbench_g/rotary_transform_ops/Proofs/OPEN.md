# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryTransformOps.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动全部 program（沿用旧 job 的 program id 与 numPids；空形状不启动）；IO 为旧 IO 的六个输入，输出窗口取旧 IO 的结果读取窗口（整行，含复制的尾部）；admissible 为旧定理的配置有效性与旧 Ready 域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 native 指令集与 cu64/off64 选择，在有效配置与 Ready 域下证明完整 grid 的结果读取等价。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 复用实际 TypedExecution 成功执行，并保留每次真实 FP32 load/cast、literal 和源算术顺序的 scatter 公式；[RoundedLocal.lean](RoundedLocal.lean) 使用旧 Work 几何和 disjoint readback 连接实际写回；[RoundedSchedule.lean](RoundedSchedule.lean) 证明未执行 Work 的输入保持、独立 CTA 顺序、完整 raw frame；[RoundedSafety.lean](RoundedSafety.lean) 按实际源码片段逐个验证 setup、indices、loads、stores 和控制流安全。复用 XorPair 的 `execution_eq` / `safety_iff` 严格地址变换，`of_strict_launches` 连接两个独立完整序列化。
- **范围：** 完整 3D grid、合法宽度限制、packed metadata、原 inplace/split/interleaved/conjugate/offset 设置、两种整数宽度、空 launch、未旋转尾部全部保留。无新增数值条件；`legal_inputs` 给出整表标准输入非空见证，公开定理及见证均接受 `#axiomsClean`。未提供 GPU 加速计时。
