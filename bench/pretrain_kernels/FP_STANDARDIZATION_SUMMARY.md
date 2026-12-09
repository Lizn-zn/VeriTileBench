# FP 公开题目统一与逐题状态汇总

范围为本 checkout 的 `bench/bug_detection/tasks`（65）和 `bench/pretrain_kernels/tasks`（269）。这是本轮工作汇总，不是原有 Codex 验证记录；未调整既有 proof_status 或 GPU 记录。

## 结果

| Bench | 总数 | 证明 | 反证 | 保留 |
|---|---:|---:|---:|---:|
| bug_detection | 65 | 14 | 50 | 1 |
| pretrain_kernels | 269 | 44 | 0 | 225 |
| 合计 | 334 | 58 | 50 | 226 |

- 334 个根入口均采用 `.single Kernels.original/candidate` 的 Program 和公开 `equivalenceProblem R := original ≡[R] candidate`，并定义 `inequivalenceProblem`；根入口无 theorem/specification/refutation 证明。原有 107 条已证公开结论搬运或改写成指定声明形式；新增 1 条无条件等价（`local_mtp_roll_fwd`）及 11 组条件定理。两条 RMSnorm precision 反证来自本轮开始时已存在的内联证明，不计为新数值见证。
- 225 道 pretrain 保留题：11 题有本轮独立编译通过的 `Conditional.rounded_agree`（FP32 存储透明）；165 题根据逐题源码差异登记未闭合的数值条件；32 题还缺元数据或执行/布局连接；17 题为只重命名私有 scratch 的结构证明缺口，**并非发现缺少新数值规则**。结构缺口尚未完成，不能把字符串规范化等同于程序证明。
- 165+32 的记录报告检查到的具体差异、候选条件及缺失证明或见证；并不证明这些条件必要，也不声称穷尽各题的可行反例/证明路线。55 道题的记录另列出存在于旧模型的辅助见证/声明，尚未验证其可作为整表 rounded-real 模型的标准域见证。
- bug_detection 的 `ben_layernorm_welford` 维持原有 NOTES；该 NOTES 记载 `CondEquivalent.equivalent`，但当前 checkout 未发现所列 `Proofs/FP/CondEquivalent.lean`（也无对应 olean），故本轮未验证原条件结论；公开入口已编译。四个已解决 bug_detection 的历史 NOTES 保留，但其状态由唯一公开 proof 文件确定，不计入开放题。
- 未修改 kernel、IO、共享模型/规则表、两套库 checkout、packages、task.json proof_status 或列出的 Codex 验证记录。未 commit、push、merge 或切换分支。本轮没有 GPU 测量。

## 编译及公理

所有实际 Lean 编译均在 `taskset -c 16-31 nice` 下，按依赖顺序使用指定的 Lean 4.29、LEAN_PATH、`--tstack=65536`，按进程退出码而非日志尾部判定。下面计数含批次间重复重编：

| Batch | 内容 | 模块数 | 通过数 | 退出码 |
|---|---|---:|---:|---:|
| bug-format | 57 已有证明语法统一，5 内联等价、2 内联反证移入 Proofs，调整下游 | 87 | 87 | 0 |
| pretrain-format | 43 内联等价移入 Proofs，调整下游 | 174 | 174 | 0 |
| roll | local_mtp_roll_fwd 新 strict 证明及聚合入口 | 3 | 3 | 0 |
| open-format | 226 个开放题根入口清理（含随后解决的 roll）、11 条条件结果及全部受影响下游 | 692 | 692 | 0 |
| rootcheck | 未在前批次直接重编的 58 个 bug_detection 公开入口 | 58 | 58 | 0 |
| **合计** | 独立模块 1010 个 | **1014** | **1014** | **0** |

[逐模块编译表及实际 axiomsClean 声明名](FP_STANDARDIZATION_BUILD.tsv)（包含每批模块名、退出码、耗时、是否打印 clean 公理输出、实际检查的名字）。108 条公开 `equivalence` / `inequivalence` 均有本轮实际 `#axiomsClean` 输出，全部仅用 standard base 的子集（propext、Quot.sound、Classical.choice）。11 条新条件定理也通过；并非所有历史辅助定理都重新逐一检查。

`grep -rn --include='*.lean' sorry bench/bug_detection bench/pretrain_kernels` 无匹配。用户给出的不限定文件类型的 grep 会匹配两个已有 `check.py` 中用于**检测 sorry** 的字符串，共四行（bug_detection/check.py 56、131；pretrain_kernels/check.py 51、141）。未改检查器来掩盖该事实。没有 Lean sorry。

## 逐题表（334 行）

“公开入口 0”表示本轮直接编译根文件 rc=0。“证明 0；clean”表示公开证明文件 rc=0 且指定结论的 axiomsClean 通过。开放题的 NOTES 有分析记录，**没有公开无条件结论**。

| Bench | 题名 | 状态 | 定理名 | 文件 | 编译/公理 |
|---|---|---|---|---|---|
| bug_detection | attention__scale3 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attention__scale3/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attention__sq16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attention__sq16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attention__sq256 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attention__sq256/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attention__sq64 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attention__sq64/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attention_bf16_softmax | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attention_bf16_softmax/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_dropout_at_eval | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_dropout_at_eval/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_fa_bf16_accum | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_fa_bf16_accum/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_future_leak | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_future_leak/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_gqa_tile_repeat | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_gqa_tile_repeat/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_no_max_sub_fp16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_no_max_sub_fp16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_qknorm_wrong_dim | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_qknorm_wrong_dim/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_query_pre_scalar | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_query_pre_scalar/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_softcap_missing | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_softcap_missing/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | attn_window_ignored | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/attn_window_ignored/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_bias_addmm | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_bias_addmm/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_ce_fused | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_ce_fused/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_ce_vocab_parallel | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_ce_vocab_parallel/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_chunked_reduction | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_chunked_reduction/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_chunked_tokens | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_chunked_tokens/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_col_parallel_tp2 | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_col_parallel_tp2/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_embedding_onehot | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_embedding_onehot/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_gelu_handrolled | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_gelu_handrolled/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_grouped_moe | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_grouped_moe/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_kv_cache_decode | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_kv_cache_decode/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_layernorm_welford | 保留：PathExact（原 NOTES 记载） | CondEquivalent.equivalent（NOTES 记载，文件缺失） | [NOTES.md](../bug_detection/tasks/ben_layernorm_welford/Proofs/NOTES.md) | 公开入口 0；NOTES 所列条件证明文件缺失，未验证 |
| bug_detection | ben_mask_add_vs_fill | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_mask_add_vs_fill/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_online_softmax | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_online_softmax/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_packed_fc1 | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_packed_fc1/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_rms_div_vs_rsqrt | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_rms_div_vs_rsqrt/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_rope_complex | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_rope_complex/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_row_parallel_tp2 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_row_parallel_tp2/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_scale_in_gemm | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_scale_in_gemm/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_silu_x_sigmoid | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/ben_silu_x_sigmoid/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | ben_softmax_logdomain | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/ben_softmax_logdomain/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | gemma_one_plus_w_bf16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/gemma_one_plus_w_bf16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | mlp_gelu_exact_vs_tanh | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/mlp_gelu_exact_vs_tanh/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | mlp_tf32_matmul | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/mlp_tf32_matmul/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe__s16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe__s16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe__s64 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe__s64/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe__scale3 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe__scale3/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe_capacity_drop | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe_capacity_drop/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe_probs_on_input | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe_probs_on_input/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe_router_bf16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe_router_bf16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe_router_softmax_swap | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe_router_softmax_swap/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | moe_topk_renorm_skipped | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/moe_topk_renorm_skipped/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm__default | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm__default/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm__n64 | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm__n64/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm__scale8 | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm__scale8/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm_cast_after | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm_cast_after/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm_fp16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm_fp16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm_layernorm_swap | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm_layernorm_swap/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm_no_upcast | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm_no_upcast/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rmsnorm_w_fp16_roundtrip | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rmsnorm_w_fp16_roundtrip/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope__sq128 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope__sq128/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope__sq16 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope__sq16/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope__sq64 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope__sq64/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_bf16_freqs | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_bf16_freqs/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_fp16_angles | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_fp16_angles/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_interleaved | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_interleaved/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_inv_freq_downcast | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_inv_freq_downcast/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_partial_ignored | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_partial_ignored/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_position_offby1 | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_position_offby1/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | rope_theta_mismatch | 反证 | inequivalence | [FPEquiv.lean](../bug_detection/tasks/rope_theta_mismatch/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | swiglu__default | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/swiglu__default/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| bug_detection | swiglu__scale3 | 证明 | equivalence | [FPEquiv.lean](../bug_detection/tasks/swiglu__scale3/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_adamw_multi_foreach_vs_loop | 证明 | equivalence | [FPEquiv.lean](tasks/local_adamw_multi_foreach_vs_loop/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_adamw_multi_triton_vs_loop | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_adamw_multi_triton_vs_loop/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_dk | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_dk/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_dq | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_dq/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_dv | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_dv/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_mla | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_mla/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_mla_dk | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_mla_dk/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_mla_dq | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_mla_dq/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_attention_baddbmm_mla_dv | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_attention_baddbmm_mla_dv/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_chunked_lm_loss_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_chunked_lm_loss_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_chunked_lm_loss_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_chunked_lm_loss_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_chunked_lm_loss_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_chunked_lm_loss_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_cross_entropy_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_cross_entropy_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_cross_entropy_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_cross_entropy_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_cross_entropy_ignore_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_cross_entropy_ignore_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_cross_entropy_ignore_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_cross_entropy_ignore_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_deepgemm_grouped_accum_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_deepgemm_grouped_accum_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_deepgemm_grouped_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_deepgemm_grouped_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_deepgemm_grouped_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_deepgemm_grouped_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_deepgemm_grouped_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_deepgemm_grouped_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_deepgemm_linear_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_deepgemm_linear_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_deepgemm_linear_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_deepgemm_linear_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_deepgemm_linear_fwd_bias | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_deepgemm_linear_fwd_bias/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_deepgemm_linear_wgrad | 证明 | equivalence | [FPEquiv.lean](tasks/local_deepgemm_linear_wgrad/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_expert_bias_update | 证明 | equivalence | [FPEquiv.lean](tasks/local_expert_bias_update/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_expert_bias_update_zero_mean | 证明 | equivalence | [FPEquiv.lean](tasks/local_expert_bias_update_zero_mean/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fa4_mla_decode | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fa4_mla_decode/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fa4_mla_prefill | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fa4_mla_prefill/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_coeff001 | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_coeff001/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_coeff001_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_coeff001_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_coeff001_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_coeff1 | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_coeff1/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_coeff1_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_coeff1_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_coeff1_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_global | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_global/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_global_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_global_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_global_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_global_odd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_global_odd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_global_odd_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_global_odd_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_global_odd_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_long | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_long/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_long_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_long_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_long_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_long_odd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_long_odd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_long_odd_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_long_odd_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_long_odd_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_odd_tokens | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_odd_tokens/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_odd_tokens_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_odd_tokens_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_odd_tokens_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_sequence | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_sequence/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_sequence_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_sequence_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_sequence_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_topk6 | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_topk6/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_topk6_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_topk6_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_topk6_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_aux_loss_topk6_odd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_fused_aux_loss_topk6_odd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_aux_loss_topk6_odd_dx | 保留：FP32 存储透明（已证条件定理） | Conditional.rounded_agree | [NOTES.md](tasks/local_fused_aux_loss_topk6_odd_dx/Proofs/NOTES.md)；[Conditional.lean](tasks/local_fused_aux_loss_topk6_odd_dx/Proofs/FP/Conditional.lean) | 公开入口 0；条件模块 0；clean |
| pretrain_kernels | local_fused_hc_head_dbase | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_head_dbase/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_head_dfn | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_head_dfn/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_head_dscale | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_head_dscale/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_head_dx | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_head_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_head_dx_hc8 | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_head_dx_hc8/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_head_fwd | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_head_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_post_bda_dbias | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_bda_dbias/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_bda_dout | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_bda_dout/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_bda_dpost | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_bda_dpost/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_bda_dres | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_bda_dres/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_bda_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_bda_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_dout | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_dout/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_dpost | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_dpost/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_dres | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_dres/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_post_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_hc_post_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_hc_pre_dbase | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_dbase/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_pre_dfn | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_dfn/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_pre_dscale | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_dscale/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_pre_dx | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_pre_dx_hc8 | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_dx_hc8/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_pre_post_fwd | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_post_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_hc_pre_y_fwd | 保留：结构证明缺口 | — | [NOTES.md](tasks/local_fused_hc_pre_y_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_permute | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_permute/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_permute_dprobs | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_permute_dprobs/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_permute_padded | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_permute_padded/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_permute_with_probs | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_permute_with_probs/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_probs_scale_dprobs | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_probs_scale_dprobs/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_probs_scale_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_probs_scale_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_probs_scale_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_probs_scale_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_router | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_router/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_router_sigmoid_bias_optimized | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_router_sigmoid_bias_optimized/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_router_sigmoid_bias_simple | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_router_sigmoid_bias_simple/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_score_for_aux_loss | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_score_for_aux_loss/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_score_for_aux_loss_routing_map | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_score_for_aux_loss_routing_map/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_swiglu_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_swiglu_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_swiglu_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_fused_swiglu_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_fused_unpermute_dmerging_probs | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_unpermute_dmerging_probs/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_fused_unpermute_padded | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_fused_unpermute_padded/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_grad_norm_foreach_vs_loop | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_grad_norm_foreach_vs_loop/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_indices_to_multihot_dprobs | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_indices_to_multihot_dprobs/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_indices_to_multihot_map | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_indices_to_multihot_map/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_indices_to_multihot_probs | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_indices_to_multihot_probs/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_masked_moe_aux_dx | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_masked_moe_aux_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_masked_moe_global_aux_dx | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_masked_moe_global_aux_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_masked_moe_seq_aux_dx | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_masked_moe_seq_aux_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_bi_linear_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_bi_linear_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_bi_linear_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_bi_linear_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_bi_linear_o_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_bi_linear_o_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_lseonly_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_lseonly_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_reuse_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_reuse_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_reuse_sink_dsink | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_reuse_sink_dsink/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_reuse_sink_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_reuse_sink_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_reuse_varlen_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_reuse_varlen_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_reuse_varlen_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_reuse_varlen_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_reuse_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_reuse_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_seqused_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_seqused_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_seqused_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_seqused_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_seqused_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_seqused_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_sink_dsink | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_sink_dsink/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_sink_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_sink_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_sink_epilogue_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_sink_epilogue_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_sink_fp32mm_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_sink_fp32mm_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_sink_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_sink_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_sink_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_sink_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_varlen_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_varlen_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_varlen_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_varlen_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_varlen_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_varlen_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_vs_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_vs_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_vs_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_vs_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_vs_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_vs_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_absorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_absorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_reuse_sink_dsink | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_reuse_sink_dsink/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_reuse_sink_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_reuse_sink_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_sink_dsink | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_sink_dsink/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_sink_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_sink_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_sink_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_sink_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_absorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_absorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_sink_dsink | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_sink_dsink/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_sink_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_sink_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_sink_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_sink_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_sink_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_sink_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_varlen_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_varlen_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_varlen_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_varlen_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_varlen_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_varlen_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_hd256_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_hd256_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_native_norm_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_native_norm_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_native_norm_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_native_norm_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_native_norm_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_native_norm_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_seqused_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_seqused_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_seqused_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_seqused_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_seqused_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_seqused_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_sink_dsink | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_sink_dsink/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_sink_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_sink_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_sink_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_sink_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_sink_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_sink_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_varlen_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_varlen_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_varlen_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_varlen_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_varlen_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_varlen_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_absorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_absorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_absorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_absorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_absorb_reuse_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_absorb_reuse_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_absorb_reuse_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_absorb_reuse_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_absorb_reuse_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_absorb_reuse_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_absorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_absorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_absorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_absorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_absorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_absorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_absorb_reuse_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_absorb_reuse_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_absorb_reuse_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_absorb_reuse_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_absorb_reuse_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_absorb_reuse_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_absorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_absorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_cp_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_cp_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_absorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_absorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_absorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_absorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_absorb_reuse_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_absorb_reuse_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_absorb_reuse_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_absorb_reuse_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_absorb_reuse_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_absorb_reuse_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_absorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_absorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_mtp_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_mtp_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_absorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_absorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_absorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_absorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_absorb_reuse_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_absorb_reuse_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_absorb_reuse_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_absorb_reuse_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_absorb_reuse_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_absorb_reuse_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_absorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_absorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_nonabsorb_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_nonabsorb_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_nonabsorb_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_nonabsorb_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_fa4_te_rope_thd_nonabsorb_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_fa4_te_rope_thd_nonabsorb_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_rope_fused | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_rope_fused/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_rope_fused_demb | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_rope_fused_demb/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_rope_fused_dkv | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_rope_fused_dkv/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mla_rope_fused_dq | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mla_rope_fused_dq/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mlp_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mlp_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mlp_fc1_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mlp_fc1_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mlp_fc2_wgrad | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mlp_fc2_wgrad/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mlp_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_mlp_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_roll_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_mtp_roll_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_mtp_roll_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_mtp_roll_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_mtp_roll_packed_dx | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_roll_packed_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_roll_packed_fwd | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_roll_packed_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_row_boundaries_closed_fwd | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_row_boundaries_closed_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_row_boundaries_open_fwd | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_row_boundaries_open_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_tail_mask_closed_fwd | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_tail_mask_closed_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_tail_mask_flat_rows_fwd | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_tail_mask_flat_rows_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_mtp_tail_mask_open_fwd | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_mtp_tail_mask_open_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_bmm_vs_loop | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_bmm_vs_loop/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_fused_vs_loop | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_fused_vs_loop/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_fused_vs_loop_wide | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_fused_vs_loop_wide/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_momentum_update | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_momentum_update/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_ns_schedule_bmm_vs_loop | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_ns_schedule_bmm_vs_loop/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_param_update | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_param_update/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_muon_spectral_normalize | 证明 | equivalence | [FPEquiv.lean](tasks/local_muon_spectral_normalize/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_muon_spectral_normalize_transposed | 证明 | equivalence | [FPEquiv.lean](tasks/local_muon_spectral_normalize_transposed/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_muon_syrk_gram | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_muon_syrk_gram/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_pad_routing_map | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_pad_routing_map/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_permute | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_permute/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_permute_with_probs | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_permute_with_probs/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_qknorm_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_qknorm_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_qknorm_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_qknorm_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_rmsnorm_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_rmsnorm_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_rmsnorm_fwd | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_rmsnorm_fwd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_rope | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_rope/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_rope_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_rope_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_rope_interleave | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_rope_interleave/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_rope_interleave_dx | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_rope_interleave_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_route | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_route/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_route_expert_bias | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_route_expert_bias/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_routed_swiglu | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_routed_swiglu/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_router_gating | 证明 | equivalence | [FPEquiv.lean](tasks/local_router_gating/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_router_gating_batch_invariant | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_router_gating_batch_invariant/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_situ_glu_b30x30_linear_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_linear_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_linear_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_linear_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_saturation_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_saturation_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_saturation_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_saturation_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_sigmoid_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_sigmoid_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_sigmoid_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_sigmoid_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_transition_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_transition_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b30x30_transition_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b30x30_transition_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b4x25_linear_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b4x25_linear_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b4x25_linear_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b4x25_linear_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b4x25_saturation_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b4x25_saturation_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b4x25_saturation_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b4x25_saturation_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b4x25_transition_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b4x25_transition_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_b4x25_transition_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_b4x25_transition_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_dx | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_dx/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_situ_glu_fwd | 证明 | equivalence | [FPEquiv.lean](tasks/local_situ_glu_fwd/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_triton_matmul | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_triton_matmul/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_router_cast | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_triton_router_cast/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_router_cast_a3b | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_triton_router_cast_a3b/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_router_cast_a7b | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_triton_router_cast_a7b/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_router_matmul | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_triton_router_matmul/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_router_matmul_default | 证明 | equivalence | [FPEquiv.lean](tasks/local_triton_router_matmul_default/Proofs/FPEquiv.lean) | 公开入口 0；证明 0；clean |
| pretrain_kernels | local_triton_router_matmul_production | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_triton_router_matmul_production/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_topk | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_triton_topk/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_triton_topk_dx | 保留：数值及元数据/执行连接缺口 | — | [NOTES.md](tasks/local_triton_topk_dx/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | local_wgrad_accum | 保留：数值条件待闭合 | — | [NOTES.md](tasks/local_wgrad_accum/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla | 保留：数值条件待闭合 | — | [NOTES.md](tasks/te_fused_attn_mla/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_dk | 保留：数值条件待闭合 | — | [NOTES.md](tasks/te_fused_attn_mla_dk/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_dq | 保留：数值条件待闭合 | — | [NOTES.md](tasks/te_fused_attn_mla_dq/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_dv | 保留：数值条件待闭合 | — | [NOTES.md](tasks/te_fused_attn_mla_dv/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_thd | 保留：结构证明缺口 | — | [NOTES.md](tasks/te_fused_attn_mla_thd/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_thd_dk | 保留：结构证明缺口 | — | [NOTES.md](tasks/te_fused_attn_mla_thd_dk/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_thd_dq | 保留：结构证明缺口 | — | [NOTES.md](tasks/te_fused_attn_mla_thd_dq/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
| pretrain_kernels | te_fused_attn_mla_thd_dv | 保留：结构证明缺口 | — | [NOTES.md](tasks/te_fused_attn_mla_thd_dv/Proofs/NOTES.md) | 公开入口 0；无公开证明可检查 |
