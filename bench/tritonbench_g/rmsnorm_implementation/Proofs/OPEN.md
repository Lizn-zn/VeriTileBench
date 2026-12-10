# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormImplementation.RoundedFP

- **结论：证明。** `specification equivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`(p₀, p₁)` 为自由参数，两侧只启动该 program；块大小 `B` 为一般参数；IO 为现有单行 IO 中该 program 的窗口（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换），按 FP32 存储；无输入条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意步长、长度、块大小与 eps，在旧假设表下证明两份源码对任意状态等价。
- **证明路线：** 复用 Legacy 的循环结构与整数地址交换；在当前任意 rounded Structural 后端证明两次循环的成功执行、循环不变量、边界安全和输出 frame，应用单 program 桥 `RoundedKernelPair.of_one_program`。支持任意 B（包括零）、公开步长与 mask；同一 program 的完整终态相等，无需假定输出地址单射。
- **范围：** 仅比较自由参数选定的 program，不扩张到 grid；无新增数值条件。`legal_inputs` 给出承认整表且在标准界内的可行输入。公开结论与见证均有 `#axiomsClean`。未提供 GPU 加速计时。
