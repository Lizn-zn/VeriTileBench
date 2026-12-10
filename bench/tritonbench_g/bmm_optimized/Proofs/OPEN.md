# 结论：已证明公开 RoundedKernelPair 等价

## VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP

- **公开结论：** [FPEquiv.lean](FPEquiv.lean) `specification equivalence (s : Shape) (c : Config) (R : Rules)`；所有现有 shape/config、所有 `R`，包括零 K/空 grid、八种整除/掩码组合、完整三轴 grouped grid 与双方独立任取允许的 program 顺序。公开 `admissible=True` 未变。
- **旧证明：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 完整保留；旧 `PairConnection.source_pair` 是对任意实际 `Algebra` 的整数 quotient/remainder 改写与 full trace 的严格相等。旧计算模型中的 live-FMA graph 是所选编译配置，不等同于一般舍入模型中的独立 dot/add，本迁移不以其数值结论代替实际 FP 结果。
- **真实后端：** [RoundedNumerics.lean](RoundedNumerics.lean)、[RoundedPrelude.lean](RoundedPrelude.lean) 复用旧整数前缀、证明与实际 model 的零字面量/FP32 load 一致（零标量辅助仅用于前缀）。[RoundedBody.lean](RoundedBody.lean) 扩展已有循环寄存器与指针不变量，实际 FP32 load 保留，`roundedDot` 使用原 `allow_tf32=False`、全部 `Plans.dots`，`roundedAccum` 先产生 dot 结果，再在原 precision slot 计算外层加法。没有把 split 和 fused 相等、舍入结合律或新数值规则作为前提。八种源码分支均验证。
- **完整执行：** [RoundedComplete.lean](RoundedComplete.lean) 完成实际循环、store/readback 与 raw 内存 frame；[RoundedSafety.lean](RoundedSafety.lean) / [RoundedWholeSafety.lean](RoundedWholeSafety.lean) 复用旧整数窗口边界，连接实际 masks/pointer 和全部可达迭代及 CTA 的 TraceSafe。
- **序列化与覆盖：** 主定理用旧 `output_owner`、`source_grid_covers` 与 `output_valid`，并复用 `serialization_mapped`、`schedule_writes`、`schedule_congruence`，独立证明任意顺序的完整读写、输出一致及外部 frame；输入区域 A/B 固定与 O 分离。不要求两边选择同一 CTA 顺序，不以列出的顺序代替公开量词。
- **见证和公理：** [RoundedWitness.lean](RoundedWitness.lean) `legal_inputs` 给出真实完整规则表舍入、非空 grid、合法标准输入、InBounds 与 exact typed InputCells。主结论与关键新引理均有 `#axiomsClean`。没有修改公开 IO、kernel、数值规则或 Legacy。
- **性能：** 候选是仓库内已有整数商/余数改写，未提供 GPU 加速计时；本轮只证明 FP 等价，不称 GPU 实测更快。
