# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalenceForward`、`specification equivalenceBackward` 分别针对 [公开题面](../FPEquiv.lean) 中前、反向比较。
- **证明路线：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 原样保留。将原 tile/chunk、signed forRangeInt 的成功执行、coverage/frame、TraceSafe 和整数地址交换迁移到实际 rounded backend，在任务私有 [RoundedForward.lean](RoundedForward.lean)、[RoundedBackward.lean](RoundedBackward.lean) 中证明。特别区分前向源码初始化 loss_sum 的未标记精度 0 和 mask/归约的 FP32 零；保留原 reduction、epsilon runtime binding、全部 log_target 分支。两侧独立行排列通过同一初始内存的有序 recurrence 读回和所有外部单元 frame 接上通用 bridge。
- **原范围：** 原有 block>0、目标/前向预测与输出分离条件，全部行、各 reduction 模式、N=0 等原题范围；未添加数值条件或改写源码。
- **公理及合法输入：** `legal_inputsForward`、`legal_inputsBackward` 构造同时承认整表的舍入与各自公开 IO 合法 StandardInputs；四个公开/见证定理均附 `#axiomsClean`。
- **证据范围：** 规则集下等价，不宣称 IEEE FP32 逐位硬件实测或加速；未提供 GPU 加速计时。
