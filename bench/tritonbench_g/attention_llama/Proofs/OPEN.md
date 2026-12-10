# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动原二维 grid 的全部 CTA，`sm_scale` 作为运行时标量参数（旧定理的标量 ABI 转换由 Ext 标量代替）；IO 为旧 native 内存布局（FP16 Q、FP16 或有符号字节 E5M2 的 K/V、FP16 输出）；admissible 为旧定理的头维度、正尺寸、输出单射与 E5M2 有符号字节条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意目标运算、标量 ABI 转换与参数，在上述条件下证明完整 grid 的 native 执行等价（固定 native 选择模型）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Source.kernel c) B c scale]`。
  - `candidate`: `fun _ => [launch (CarrySource.kernel c) B c scale]`。
- **候选源码说明（公开入口原文）：** The candidate adds the carried normalizer first: `l_prev + sum(p, 1)`.
- **保留的旧 headline：** `specification attention_kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 需在实际 kernel AST 核对运算次序及每个 literal/cast tag；只有完全相同的舍入输入或已准入的局部等式才可用于全域结果。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 Rounded 执行迁移（本轮）

- `RoundedNormalizer.lean` 使用 Legacy 的 `Source.parts` / `CarrySource.parts`，准确定位 FP16 与 FP8 路径中实际 FP32 `l_curr` 的交换；比较四种 causal/byte 分支，保持 reduction plan、精度和所有上下文原样。交换的 `Ext.add` 在所有 Ext 值（含非有限值）上精确相等。
- `RoundedOrdering.lean` 复用 `Source.source_split`、`CarrySource.source_split` 和 `before_eq` / `after_eq`，给出任意循环实际前驱状态上的 `same_source`（执行成功/失败均相等及 TraceSafe 等价）以及完整任意同序 launch 的 `no_strong_refutation`。它不是任意两个独立序列化的等价声明。
- `RoundedAliasWitness.lean` 的 `legal_cross_program_alias` 给出满足整张规则表、StandardInputs、公开 admissible / InBounds / exact-cell 的两 CTA 例子：B=1、NH=1、H=65、N=1、D=16，输出与 Q 同 region，query row stride=0，输出 stride=16 且输出单射。首 CTA 的输出地址与次 CTA 的 Q 地址相同。Legacy `WholePair` 从同一初始 caller state 单独执行各 CTA 再合并，不覆盖这种后续 CTA 可观察前次写回的 serial schedule。
- 仍缺独立序列化下的共同结果/安全/frame；该合法 alias 例子只是证明旧并行合并桥的分离条件不成立，并未声称不同输出。因为同序执行等价，不能生成公开强反证。保持 OPEN，不修改公开规格。
- 上述公开辅助引理均通过 `#axiomsClean`，仅依赖标准公理。未提供 GPU 加速计时。
