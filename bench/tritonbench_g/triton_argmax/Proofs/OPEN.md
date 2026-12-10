# 已证明：dimension 与 global 完整 grid

- **结论：等价。** `equivalenceDimension`、`equivalenceGlobal` 均直接针对不变的 [公开题面](../FPEquiv.lean)，覆盖两种 index64 路径、旧公开配置及两侧独立的完整 grid serialization。global 第一级全部 CTA 后为第二级 gather，dimension 是全 grid 逐 chunk 归约。旧 [LegacyFPEquiv.lean](LegacyFPEquiv.lean) 原文完整保留。

## 实际迁移：dimension（已证明）

[FPEquiv.lean](FPEquiv.lean) 中的 `equivalenceDimension` 直接证明不变的 `originalDimension c index64 ≡[R] candidateDimension c index64`。范围为原始完整 grid 的所有合法 CTA，M/N/K 所有已公开配置（含非空 N 的公开条件）、两种 index64 路径、原有掩码和 source precision；两侧序列化任意且独立。

- `RoundedDimensionStep` / `RoundedDimensionLoop` 将 Legacy 的逐 chunk 递推迁移到真正的 Ext 后端：实际 FP32 load 舍入、NaN 旗标、左起离散 argmax、indexedMax 的真实 max/fallback、原始值 reread 和比较保留；不使用旧固定 Word 树或修改 FP 值。更新递推的同一初始输入区域决定性已证。
- `RoundedDimensionExecution`、`RoundedDimensionSafety` 连接全部实际循环、mask、整型输出与精确 frame；`RoundedDimensionGrid` 复用 Legacy 的组坐标、地址单射与 `JITPair.Dimension.kernel_run/kernel_safe`，连接完整独立 serialization 和各 output owner，输入区域不变。
- `RoundedDimensionPublic.completeDimension` 组装两侧成功、安全、输出单元一致和两侧 frame；`RoundedDimensionWitness.legal_dimension_inputs` 给出 outer=extent=inner=1、合法非空输入及整表舍入见证。所有公开及必要连接定理经 `#axiomsClean`。

## 实际迁移：global（已证明）

- `RoundedGlobalSelection` / `RoundedGlobalPrecast` 根据实际 indexedMax 的 leftmost 和 fallback，证明所有第一阶段选中地址都在标准界内的有限活动区；实际 FP32 load 与无 mask reread 均保留。这并非使用旧固定树或假设完整原生 `GlobalPrograms`；`RoundedGlobalGap` 保留旧模型缺口与真实候选 shift 的同序执行/安全连接。
- `RoundedGlobalClamp` / `RoundedGlobalConvert` 证明标准输入界与实际舍入的有限性、单调性、near 和 exactOn 足以使全部 9 种有符号/无符号/布尔 scratch 的 clamp 和 partial 截断合法。`RoundedGlobalIntegerStore` / `RoundedGlobalFloatingStore` 连接真实 store tag，FP16/BF16 未标记 cast，FP64 显式 fp64 slot，以及整数和布尔的真实转换。
- `RoundedGlobalFirst`、`RoundedGlobalFirstSafety`、`RoundedGlobalCompleteSafety` 完成两种 index64、四种浮点和九种整数 dtype 的第一阶段实际成功、选择和访问安全。`RoundedGlobalGrid`、`RoundedGlobalGridSafety` 复用新 `schedule_writes` bridge，证明两个完全独立的第一阶段任意序列化都产生相同 scratch、索引与外部 frame。`RoundedGlobalIntegerSecond` 与 `RoundedGlobalFloatingSecond` 连接原第二阶段，保持 BF16 选值前实际 fp32 精度 slot、FP32 reload、NaN 选择与 pad、整数/布尔归约及真实 gather；选址严格小于公开 midBlock，索引窗口由原 IO 推出，无需新增 `blocks ≤ midBlock` 条件。
- `RoundedGlobalPublic.completeGlobal` 把完整两阶段结论接到公开 Pair；`RoundedGlobalWitness.legal_global_inputs` 给出合法非空整表和 StandardInputs 见证。
- 两个 headline 均有 `#axiomsClean`，只允许标准公理。未提供 GPU 加速计时；保留原全部来源及公开范围，不声称 GPU 实测优化。
