# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 (batch, row) program；区域名取公开 IO 的 "x"/"weights"/"out"，步长、宽度与 eps 取自几何 `g`，块大小 `B` 为一般参数；IO 为现有整 grid IO（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换，窗口不依赖 program id），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下对任意区域、步长、宽度、块大小与 eps 证明两份完整源码对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [launch (source Bool.false g B) g]`。
  - `candidate`: `fun _ => [launch (source Bool.true g B) g]`。
- **候选源码说明（公开入口原文）：** The candidate commutes a natural row-address product.
- **保留的旧 headline：** `specification source_candidate_equivalence`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 本次实际 Legacy/bridge 迁移核对（仍 OPEN）

核对 `RmsIO.source_safe`、`RmsIO.schedule_safe`、`RmsIO.grid_run`，旧完整 IO 安全/执行明确依赖 `OutputUnique g.parameters`，且使用固定 blockSize。公开 admissible=True、B 任意；任意 strided geometry 可以有重叠输出，未证明合法序列化间写回相容，不能直接应用旧完整 grid 定理。需要在原域内处理重叠与 B 的覆盖，不可擅加 injectivity 或固定 B。未建立强反证。


## 具体的公开 IO 连接问题（已形式化）

- `RoundedBindingGap.same` 将 Legacy 的自然数地址乘法交换迁移到实际任意 `Algebra Ext` 的整段执行和 `TraceSafe`，包括失败；`no_strong_refutation` 使用通用 `serialization_mapped`/`schedule_congruence`，证明候选可以复用原版的同一允许顺序和完整 state。因此不能把顺序不同或任一方失败当成强反证。
- 尝试把旧逐行执行/完整 grid 连接到公开 `InputCells` 时发现题面类型不匹配：`IO.FP.io` 使用 `ofAlgorithmAt ... (fun _ => .fp32)`，`input_channel_dtype` 证明每个输入端口的确切标签为 `.fp32`；`public_input_reads_default` 证明在公开 exact-cell 绑定下，用实际 `.real` read 读取每个活跃输入格只能得到默认值，而非绑定的 payload。
- `actual_input_load` 直接定位两侧真实源码 first-pass 循环中的 X load（第 3 条 statement），`actual_load_uses_real_cells` 展开其实际 `ComputeOp.load .fp32`：先运行 `.load .real`，再调用 `A.fp32Load`。这不是 FP32 数值舍入问题；旧证明中有效 `.real` 读值不能通过现有 `.fp32` cell 绑定迁移。
- 按不得修改公开题面的要求保留 OPEN。需要由题面维护者统一实际 source load 所读标签与公开 IO exact-cell 绑定，并重新验证真实输入了合法 payload；同时对独立任意 grid 顺序核对写入重叠。没有补设新数值规则，也不拿读到了默认值的执行代替有效 FP32 输入上的保证。六条辅助结论带 `#axiomsClean`。
- 仍覆盖完整二维 `(batch,row)` grid，不替换为 pid=0。未提供 GPU 加速计时。
