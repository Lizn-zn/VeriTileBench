# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RopeEmbedding.RoundedFP

- **结论：等价。** 新公开 `specification equivalence`，保留原题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：(row, group) 为自由参数，两侧只启动该 program；IO 与 RealCorrect 复用的 fast_rope_embedding Interface.memory 相同（原地 Q 行与 cos/sin 窗口）；admissible 与 fast_rope_embedding 相同：launch 条件与连续步长。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意参数与前向/反向证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 迁移前的接口核对（历史记录）

- **当前实际 launch：**
  - `original`: `fun _ => [launch (Kernels._rope_embeddingKernel "Q" "C" "S" QR CR SR r.sequence r.dimension r.heads r.block back) row group]`。
  - `candidate`: `fun _ => [launch (Kernels._rope_embedding_index_commutedKernel "Q" "C" "S" QR CR SR r.sequence r.dimension r.heads r.block back) row group]`。
- **候选源码说明（公开入口原文）：** The candidate commutes an integer index product.
- **保留的旧 headline：** `specification rope_embedding_index_commuted_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 当前证明与验收范围

- `Proofs/FPEquiv.lean`：`equivalence` 使用 `RoundedKernelPair.of_one_program`；比较任意 `Ext` 代数上的实际 kernel，因此不依赖新增 FP 规则或有限运行中间值。
- 复用 `RopeEmbedding.Source.complete_correctness` 和 `FastRopeEmbedding.SourceSafety.source_safe`，直接将真实调用的行、head group、步长及公开 InBounds 代入；四头循环的两个输入半部、两个写回以及整个外部 frame 均覆盖。
- 对普通版 constexpr GROUP_SIZE=4 的真实第 8 个语句给出精确源分解，`head_step` / `source_exec` / `source_safe` 证明同一性的完整执行和安全连接；不把 fast 版运行寄存器误用于此版本。
- `legal_inputs`：heads=1、dimension=2 的实际非空选定 program，整表舍入、标准输入及可读写边界成立。公开结论和见证均检查 `#axiomsClean`。范围仍为原版和候选的指定 (row, group) 单次 program，非完整 grid，不提供 GPU 加速计时。
