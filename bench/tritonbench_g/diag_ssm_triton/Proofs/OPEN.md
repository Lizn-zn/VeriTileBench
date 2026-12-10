# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DiagSsmTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 kernel 选择（`Stage`）与 program：四个旧定理合为一个题目，`pid` 为自由参数，两侧只启动该 program（axis 0）；IO 为现有单 kernel IO 中该 program 的窗口（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换，窗口依赖 program id），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理分四条（实数/复数 × 前向/反向），在空假设表下证明两份完整源码对任意状态成功并逐单元一致。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => match s with | .forward complex p => [.at (if complex then Kernels.complexForwardTyped p.s p.x p.y p.l length p.batch p.dim p.B else Kernels.forwardTyped p.s p.x p.l p.y length p.batch p.dim p.B) pid] | .backward complex p => [.at (if complex then Kernels.complexBackwardTyped p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B else Kernels.backwardTyped p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B) pid]`。
  - `candidate`: `fun _ => match s with | .forward complex p => [.at (if complex then Kernels.complexForwardIndexCommuted p.s p.x p.y p.l length p.batch p.dim p.B else Kernels.forwardIndexCommuted p.s p.x p.l p.y length p.batch p.dim p.B) pid] | .backward complex p => [.at (if complex then Kernels.complexBackwardIndexCommuted p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B else Kernels.backwardIndexCommuted p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B) pid]`。
- **候选源码说明（公开入口原文）：** The candidate writes the column index as `block * pid`.
- **保留的旧 headline：** `specification forward_equiv`, `specification backward_equiv`, `specification complexForward_equiv`, `specification complexBackward_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧入口依赖 ProfiledRewrite/ProfiledMemory 的 execution/guarded 语义；即使两执行的 Option 结果相等，也须补齐实际 rounded 后端成功运行、公开 InBounds 导出的 TraceSafe、输出 cell 和外部 frame。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。


## 实际舍入迁移的部分证明（仍 OPEN）

- `RoundedSameOrder.lean`：复用 Legacy `FPExecution.forward_success` / `backward_success` / 两个 complex 成功引理（它们对任意代数成立）；`source_pair` 在真实四份源代码上证明第 3 个 signed column-index 乘法交换后完整执行与 TraceSafe 等同。`complete` 证明每个原/候选源成功并返回同一 state，`no_strong_refutation` 排除实际唯一序列化的强反证。
- 仍缺公开 `ofAlgorithmAt` FP32 exact-cell 窗口与实际读取/写入类型和完整访问安全/外部 frame 的连接。现有 Real IO 的安全引理依赖 BlockState/区域分离，不能据此添条件到公开 admissible=True。上述同状态成功不足以替代完整公开题。
- 上述辅助定理有 `#axiomsClean`，没有修改原题或新增数值规则，没有 GPU 加速计时；仍不注册公开 headline。
