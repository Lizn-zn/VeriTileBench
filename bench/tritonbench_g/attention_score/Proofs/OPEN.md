# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 job（沿用 Real IO 的 program id；空派发时不启动）；IO 为现有 Algorithm IO 的四个平铺输入与输出（经 `ofAlgorithmAt` 转换，窗口不依赖 program id），浮点通道按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意数值规则集 R，在源码局部域（实际到达的 FP32 qk 与 scale 乘法位点）下证明单个 kernel 对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (kernel c offset size scale window complement) c`。
  - `candidate`: `fun _ => launches (scalarLeftKernel c offset size scale window complement) c`。
- **候选源码说明（公开入口原文）：** The candidate writes the FP32 score scaling as `qk_scale * qk`.
- **保留的旧 headline：** `specification score_scaling_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 Legacy / rounded 全 grid 连接检查

`RoundedBindingGap.lean` 的 `public_source` 将公开 source 接到旧 FPEngine 源码，`prelude_run` 与 `actual_loaded_key` 在真正 rounded 后端证明完整前缀的实际 K load；旧 dot adapter 只作为该无 dot 前缀的辅助证明，不能代替整个 loop。 `public_input_dtype` 和 `public_input_reads_default` 证明公开 exact-cell IO 的活跃输入均标为 .fp32，而用 .real 读取时返回 default；`key_load_uses_real` 定位真实 K load 的标签读取不匹配。需要维护者确认并统一题面 IO 与 Structural FP32 load 的 payload 标签，不能把读取 default 当成完成实际 FP32 输入比较。

`RoundedSameSource.lean` 直接在实际 rounded 后端证明任意 Ext（含特殊值）下同一 FP32 乘法操作数交换、全部 window/evenM/evenN 分支、完整实际循环的执行相等。 `no_strong_refutation` 进一步把原版任意完整 CTA 排列映射为候选相同的合法 CTA 排列，包含 empty dispatch，排除了所有候选排列均观察不等的强反证。仍未验证两侧独立完整排列的 success/safety/frame 及公开标签连接，不改变公开题面，不登记 headline。所有辅助结论审计公理。候选未提供 GPU 加速计时。
