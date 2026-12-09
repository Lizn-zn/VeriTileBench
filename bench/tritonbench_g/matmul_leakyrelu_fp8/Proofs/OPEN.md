# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.RoundedFP

- **结论：证明。** `specification equivalence`，直接针对公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整分组 grid（Source.tiles 个 program）上以任意顺序启动；IO 为 A、B 输入与 FP16 输出 C（按缓冲区步长）；admissible 保留旧定理的缓冲区布局条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在严格 FP32 软件乘法代数下证明两份完整 grid 程序等价。
- **证明路线：** [RoundedBackend.lean](RoundedBackend.lean) 复用 Legacy 的 `programExecution`、`Pair.epilogue_equal` 与实际源分解；对原 FP32 dotAcc 的具体类型及 options 证明当前 Rounded 后端回调总是成功并与旧 generic DotAcc 相同，实际 compareLe 及 extended-real 乘法交换也在所有值上成立。仅连接确实达到的回调，不将旧替代后端认作真实舍入后端，更不假设 FP32 load 为 id。通过动态 K 循环的执行/安全 congruence 证明两份实际 kernel 的严格转移。
- **范围：** 完整 grouped grid（含 K=0、空 grid、任意合法输入 stride、原 FP16 输出 tag、两种 activation 分支）。复用旧 writer 唯一性/输出覆盖，`schedule_writes` 与 `of_strict_launches_on` 处理两侧独立序列化、所有合法输出和 frame。无新增数值条件；存在承认整表、标准界内的输入见证 `legal_inputs`。两条公开检查通过 `#axiomsClean`。虽然历史任务名含 fp8，公开本对实际输入绑定是 FP32；未提供 GPU 加速计时。
