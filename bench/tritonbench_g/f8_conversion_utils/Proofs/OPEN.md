# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。单个 program（pid 任意，沿用旧公开 IO 的单程序窗口）：一次 launch 一个 program；IO 为该 program 的有效输入块与输出块，dtype 为 profile 的存储 dtype；旧定理无输入条件，admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对六种存储 profile 与任意区域/N/B 证明两个完整类型化 kernel 等价（GuardedFragment，空假设表），只交换整数下标乘法的操作数。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (Source.kernel p Y X N B) pid]`。
  - `candidate`: `fun _ => [.at (Source.indexCommuted p Y X N B) pid]`。
- **候选源码说明（公开入口原文）：** The candidate commutes the integer index multiplication.
- **保留的旧 headline：** `specification conversion_index_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 使用不同 IO 判断或证明接口；需从这两个实际 source 的执行与安全结果得到当前 ProgramIO exact-cell 输入和原 observer/frame 的完整判断，不能仅由旧 ≡[[]] 的定理名推出。 单 program context 可用 of_one_program(_on) 或 of_strict；还需把 actual pids、参数、原合同映射到旧执行证明，而不是改成 pid=0。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
