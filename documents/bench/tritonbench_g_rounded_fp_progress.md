# TritonBench-G 舍入实数 FP 公开题进度

基线：`94bdfcbe`。目标为该基线 167 个含 `Proofs/OPEN.md` 的任务（另外 17 个旧格式任务保持原样）。表按新 `Proofs/FPEquiv.lean` 实际声明统计；拆分任务仅在所有公开子题都有结论时记为完成。此表跨本轮独立 PR，**不是 main 当前验收记录，也不是 GPU 测量报告**。

- 任务数：167；公开子题数：191。
- 已证明全部子题：25；已反证全部子题：0；仍 OPEN：142；部分证明：0。
- 新公开结论声明：28。
- OPEN 说明是源级迁移缺口登记，不是无条件不可能证明的定理。未闭合任务没有计入已证；包含整个 IO 和两侧独立 serialization 的完整执行结论才计入。

| 任务 | 公开子题数 | 状态 | 新声明 | 未闭合处 |
|---|---:|---|---|---|
| [adam_update_triton](../../bench/tritonbench_g/adam_update_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/adam_update_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [add_example](../../bench/tritonbench_g/add_example/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/add_example/Proofs/FPEquiv.lean) | — |
| [add_value](../../bench/tritonbench_g/add_value/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/add_value/Proofs/FPEquiv.lean) | 数值 slot 一致性 |
| [apply_penalty](../../bench/tritonbench_g/apply_penalty/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/apply_penalty/Proofs/FPEquiv.lean) | 数值规则及守卫 |
| [attention_forward_triton](../../bench/tritonbench_g/attention_forward_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_forward_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [attention_fwd_triton1](../../bench/tritonbench_g/attention_fwd_triton1/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_fwd_triton1/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [attention_fwd_triton2](../../bench/tritonbench_g/attention_fwd_triton2/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_fwd_triton2/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [attention_fwd_triton3](../../bench/tritonbench_g/attention_fwd_triton3/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_fwd_triton3/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [attention_kernel](../../bench/tritonbench_g/attention_kernel/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_kernel/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [attention_kernel_aligned](../../bench/tritonbench_g/attention_kernel_aligned/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/attention_kernel_aligned/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [attention_llama](../../bench/tritonbench_g/attention_llama/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_llama/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [attention_score](../../bench/tritonbench_g/attention_score/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attention_score/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [attn_fwd_causal](../../bench/tritonbench_g/attn_fwd_causal/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attn_fwd_causal/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [attn_fwd_triton](../../bench/tritonbench_g/attn_fwd_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/attn_fwd_triton/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [batched_vecmat_mult](../../bench/tritonbench_g/batched_vecmat_mult/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/batched_vecmat_mult/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [bgmv_expand_slice](../../bench/tritonbench_g/bgmv_expand_slice/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/bgmv_expand_slice/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [block_sparse_attn](../../bench/tritonbench_g/block_sparse_attn/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/block_sparse_attn/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [bmm_chunk_bwd](../../bench/tritonbench_g/bmm_chunk_bwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/bmm_chunk_bwd/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [bmm_chunk_fwd](../../bench/tritonbench_g/bmm_chunk_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/bmm_chunk_fwd/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [bmm_optimized](../../bench/tritonbench_g/bmm_optimized/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/bmm_optimized/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [cache_transform_triton](../../bench/tritonbench_g/cache_transform_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/cache_transform_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunk_bwd_dqkg](../../bench/tritonbench_g/chunk_bwd_dqkg/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_bwd_dqkg/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunk_cumsum_kernel](../../bench/tritonbench_g/chunk_cumsum_kernel/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_cumsum_kernel/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [chunk_cumsum_vector](../../bench/tritonbench_g/chunk_cumsum_vector/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_cumsum_vector/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [chunk_delta_fwd](../../bench/tritonbench_g/chunk_delta_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_delta_fwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunk_gate_recurrence](../../bench/tritonbench_g/chunk_gate_recurrence/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_gate_recurrence/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunk_gated_attention](../../bench/tritonbench_g/chunk_gated_attention/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_gated_attention/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [chunk_gla_fwd](../../bench/tritonbench_g/chunk_gla_fwd/Proofs/OPEN.md) | 5 | OPEN | [—](../../bench/tritonbench_g/chunk_gla_fwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunk_gla_simple](../../bench/tritonbench_g/chunk_gla_simple/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_gla_simple/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [chunk_retention](../../bench/tritonbench_g/chunk_retention/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_retention/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunk_retention_ops](../../bench/tritonbench_g/chunk_retention_ops/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunk_retention_ops/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [chunked_cumsum_fwd](../../bench/tritonbench_g/chunked_cumsum_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/chunked_cumsum_fwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [context_attn_bloom](../../bench/tritonbench_g/context_attn_bloom/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/context_attn_bloom/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [context_attn_fwd](../../bench/tritonbench_g/context_attn_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/context_attn_fwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [context_attn_llama](../../bench/tritonbench_g/context_attn_llama/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/context_attn_llama/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [context_attn_mistral](../../bench/tritonbench_g/context_attn_mistral/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/context_attn_mistral/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [context_attn_nopad](../../bench/tritonbench_g/context_attn_nopad/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/context_attn_nopad/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [cosine_compute](../../bench/tritonbench_g/cosine_compute/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/cosine_compute/Proofs/FPEquiv.lean) | — |
| [cross_entropy1](../../bench/tritonbench_g/cross_entropy1/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/cross_entropy1/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [cross_entropy2](../../bench/tritonbench_g/cross_entropy2/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/cross_entropy2/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [cross_entropy_ops](../../bench/tritonbench_g/cross_entropy_ops/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/cross_entropy_ops/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [decay_cumsum](../../bench/tritonbench_g/decay_cumsum/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/decay_cumsum/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [dequantize_matmul](../../bench/tritonbench_g/dequantize_matmul/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/dequantize_matmul/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [dequantize_rowwise](../../bench/tritonbench_g/dequantize_rowwise/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/dequantize_rowwise/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [destindex_copy](../../bench/tritonbench_g/destindex_copy/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/destindex_copy/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [destindex_copy_kv1](../../bench/tritonbench_g/destindex_copy_kv1/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/destindex_copy_kv1/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [destindex_copy_kv2](../../bench/tritonbench_g/destindex_copy_kv2/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/destindex_copy_kv2/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [diag_ssm_triton](../../bench/tritonbench_g/diag_ssm_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/diag_ssm_triton/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [dropout_triton](../../bench/tritonbench_g/dropout_triton/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/dropout_triton/Proofs/FPEquiv.lean) | — |
| [embedding_triton_kernel](../../bench/tritonbench_g/embedding_triton_kernel/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/embedding_triton_kernel/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [f8_conversion_utils](../../bench/tritonbench_g/f8_conversion_utils/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/f8_conversion_utils/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [fast_ce_loss](../../bench/tritonbench_g/fast_ce_loss/Proofs/OPEN.md) | 3 | OPEN | [—](../../bench/tritonbench_g/fast_ce_loss/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [fast_layernorm](../../bench/tritonbench_g/fast_layernorm/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fast_layernorm/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [fast_rms_layernorm](../../bench/tritonbench_g/fast_rms_layernorm/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fast_rms_layernorm/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [fast_rope_embedding](../../bench/tritonbench_g/fast_rope_embedding/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fast_rope_embedding/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [fifth_order_sph_harmonics](../../bench/tritonbench_g/fifth_order_sph_harmonics/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fifth_order_sph_harmonics/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [flash_attn](../../bench/tritonbench_g/flash_attn/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/flash_attn/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [flash_decode2_llama](../../bench/tritonbench_g/flash_decode2_llama/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/flash_decode2_llama/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [flash_decode2_phi](../../bench/tritonbench_g/flash_decode2_phi/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/flash_decode2_phi/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [fused_activation](../../bench/tritonbench_g/fused_activation/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_activation/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [fused_layernorm_triton](../../bench/tritonbench_g/fused_layernorm_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_layernorm_triton/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [fused_recurrent_delta](../../bench/tritonbench_g/fused_recurrent_delta/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_recurrent_delta/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [fused_recurrent_hgrn](../../bench/tritonbench_g/fused_recurrent_hgrn/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_recurrent_hgrn/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [fused_recurrent_retention](../../bench/tritonbench_g/fused_recurrent_retention/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_recurrent_retention/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [fused_rotary_embedding](../../bench/tritonbench_g/fused_rotary_embedding/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_rotary_embedding/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [fused_rwkv6_kernel](../../bench/tritonbench_g/fused_rwkv6_kernel/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/fused_rwkv6_kernel/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [geglu_tanh_triton](../../bench/tritonbench_g/geglu_tanh_triton/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/geglu_tanh_triton/Proofs/FPEquiv.lean) | — |
| [index_select_bwd](../../bench/tritonbench_g/index_select_bwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/index_select_bwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [index_select_cat](../../bench/tritonbench_g/index_select_cat/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/index_select_cat/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [int8_quantization](../../bench/tritonbench_g/int8_quantization/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/int8_quantization/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [int_scaled_matmul](../../bench/tritonbench_g/int_scaled_matmul/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/int_scaled_matmul/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [isfinite_kernel](../../bench/tritonbench_g/isfinite_kernel/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/isfinite_kernel/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [iv_dependent_matmul](../../bench/tritonbench_g/iv_dependent_matmul/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/iv_dependent_matmul/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [kcache_copy_triton](../../bench/tritonbench_g/kcache_copy_triton/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/kcache_copy_triton/Proofs/FPEquiv.lean) | — |
| [kldiv_compute](../../bench/tritonbench_g/kldiv_compute/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/kldiv_compute/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [kldiv_ops](../../bench/tritonbench_g/kldiv_ops/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/kldiv_ops/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [kldiv_triton](../../bench/tritonbench_g/kldiv_triton/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/kldiv_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [kv_cache_copy](../../bench/tritonbench_g/kv_cache_copy/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/kv_cache_copy/Proofs/FPEquiv.lean) | — |
| [kv_cache_filling](../../bench/tritonbench_g/kv_cache_filling/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/kv_cache_filling/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [l2_norm_bwd](../../bench/tritonbench_g/l2_norm_bwd/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/l2_norm_bwd/Proofs/FPEquiv.lean) | — |
| [l2_norm_triton1](../../bench/tritonbench_g/l2_norm_triton1/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/l2_norm_triton1/Proofs/FPEquiv.lean) | — |
| [l2_norm_triton2](../../bench/tritonbench_g/l2_norm_triton2/Proofs/OPEN.md) | 2 | 等价 | [`equivalenceBackward`, `equivalenceForward`](../../bench/tritonbench_g/l2_norm_triton2/Proofs/FPEquiv.lean) | — |
| [layer_norm_fwd](../../bench/tritonbench_g/layer_norm_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/layer_norm_fwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [layer_norm_liger](../../bench/tritonbench_g/layer_norm_liger/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/layer_norm_liger/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [layer_norm_ops](../../bench/tritonbench_g/layer_norm_ops/Proofs/OPEN.md) | 2 | 等价 | [`equivalenceForward`, `equivalenceBackward`](../../bench/tritonbench_g/layer_norm_ops/Proofs/FPEquiv.lean) | — |
| [layer_norm_triton](../../bench/tritonbench_g/layer_norm_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/layer_norm_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [layer_norm_welfold](../../bench/tritonbench_g/layer_norm_welfold/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/layer_norm_welfold/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [layernorm_fwd_triton](../../bench/tritonbench_g/layernorm_fwd_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/layernorm_fwd_triton/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [llama_ff_triton](../../bench/tritonbench_g/llama_ff_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/llama_ff_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [log_softmax](../../bench/tritonbench_g/log_softmax/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/log_softmax/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [logsumexp_fwd](../../bench/tritonbench_g/logsumexp_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/logsumexp_fwd/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [lora_expand_gemv](../../bench/tritonbench_g/lora_expand_gemv/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/lora_expand_gemv/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [masked_add_cuda](../../bench/tritonbench_g/masked_add_cuda/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/masked_add_cuda/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [masked_select](../../bench/tritonbench_g/masked_select/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/masked_select/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [matmul_dequant_int4](../../bench/tritonbench_g/matmul_dequant_int4/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_dequant_int4/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [matmul_dequantize](../../bench/tritonbench_g/matmul_dequantize/Proofs/OPEN.md) | 4 | OPEN | [—](../../bench/tritonbench_g/matmul_dequantize/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [matmul_kernel](../../bench/tritonbench_g/matmul_kernel/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_kernel/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [matmul_leakyrelu](../../bench/tritonbench_g/matmul_leakyrelu/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_leakyrelu/Proofs/FPEquiv.lean) | 反例模型连接 |
| [matmul_leakyrelu_fp8](../../bench/tritonbench_g/matmul_leakyrelu_fp8/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_leakyrelu_fp8/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [matmul_persistent_triton](../../bench/tritonbench_g/matmul_persistent_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_persistent_triton/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [matmul_tma](../../bench/tritonbench_g/matmul_tma/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_tma/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [matmul_triton1](../../bench/tritonbench_g/matmul_triton1/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_triton1/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [matmul_triton2](../../bench/tritonbench_g/matmul_triton2/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_triton2/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [matmul_triton_autotune](../../bench/tritonbench_g/matmul_triton_autotune/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matmul_triton_autotune/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [matrix_reduction](../../bench/tritonbench_g/matrix_reduction/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/matrix_reduction/Proofs/FPEquiv.lean) | — |
| [matrix_transpose](../../bench/tritonbench_g/matrix_transpose/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/matrix_transpose/Proofs/FPEquiv.lean) | — |
| [matrix_vector_multip](../../bench/tritonbench_g/matrix_vector_multip/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/matrix_vector_multip/Proofs/FPEquiv.lean) | FMA/精度及守卫 |
| [max_reduction](../../bench/tritonbench_g/max_reduction/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/max_reduction/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [mean_reduction](../../bench/tritonbench_g/mean_reduction/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/mean_reduction/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [mixed_sparse_attention](../../bench/tritonbench_g/mixed_sparse_attention/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/mixed_sparse_attention/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [mul_exponent_compensator](../../bench/tritonbench_g/mul_exponent_compensator/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/mul_exponent_compensator/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [nested_loops_processing](../../bench/tritonbench_g/nested_loops_processing/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/nested_loops_processing/Proofs/FPEquiv.lean) | — |
| [parallel_attention](../../bench/tritonbench_g/parallel_attention/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/parallel_attention/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [parallel_retention_attention](../../bench/tritonbench_g/parallel_retention_attention/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/parallel_retention_attention/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [pow_scalar_tensor](../../bench/tritonbench_g/pow_scalar_tensor/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/pow_scalar_tensor/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [quantize_copy_kv](../../bench/tritonbench_g/quantize_copy_kv/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/quantize_copy_kv/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [quantize_kv_copy](../../bench/tritonbench_g/quantize_kv_copy/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/quantize_kv_copy/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [quantize_kv_transform](../../bench/tritonbench_g/quantize_kv_transform/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/quantize_kv_transform/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [rbe_triton_transform](../../bench/tritonbench_g/rbe_triton_transform/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rbe_triton_transform/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [relu_strided_buffer](../../bench/tritonbench_g/relu_strided_buffer/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/relu_strided_buffer/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [relu_triton_kernel](../../bench/tritonbench_g/relu_triton_kernel/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/relu_triton_kernel/Proofs/FPEquiv.lean) | — |
| [reversed_cumsum](../../bench/tritonbench_g/reversed_cumsum/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/reversed_cumsum/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [reversed_cumsum_scalar](../../bench/tritonbench_g/reversed_cumsum_scalar/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/reversed_cumsum_scalar/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [rms_matmul_rbe](../../bench/tritonbench_g/rms_matmul_rbe/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/rms_matmul_rbe/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [rms_norm_triton](../../bench/tritonbench_g/rms_norm_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rms_norm_triton/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [rms_rbe_matmul](../../bench/tritonbench_g/rms_rbe_matmul/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rms_rbe_matmul/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [rmsnorm_fused](../../bench/tritonbench_g/rmsnorm_fused/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rmsnorm_fused/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [rmsnorm_fused_llama](../../bench/tritonbench_g/rmsnorm_fused_llama/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rmsnorm_fused_llama/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [rmsnorm_implementation](../../bench/tritonbench_g/rmsnorm_implementation/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rmsnorm_implementation/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [rmsnorm_triton](../../bench/tritonbench_g/rmsnorm_triton/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rmsnorm_triton/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [rope_backward_transform](../../bench/tritonbench_g/rope_backward_transform/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rope_backward_transform/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [rope_embedding](../../bench/tritonbench_g/rope_embedding/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rope_embedding/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [rope_transform](../../bench/tritonbench_g/rope_transform/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rope_transform/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [rotary_emb](../../bench/tritonbench_g/rotary_emb/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rotary_emb/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [rotary_emb_nopad](../../bench/tritonbench_g/rotary_emb_nopad/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rotary_emb_nopad/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [rotary_transform](../../bench/tritonbench_g/rotary_transform/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rotary_transform/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [rotary_transform_ops](../../bench/tritonbench_g/rotary_transform_ops/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/rotary_transform_ops/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [seeded_dropout](../../bench/tritonbench_g/seeded_dropout/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/seeded_dropout/Proofs/FPEquiv.lean) | — |
| [sgmv_expand_slice](../../bench/tritonbench_g/sgmv_expand_slice/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/sgmv_expand_slice/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [sin_computation](../../bench/tritonbench_g/sin_computation/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/sin_computation/Proofs/FPEquiv.lean) | — |
| [sin_kernel](../../bench/tritonbench_g/sin_kernel/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/sin_kernel/Proofs/FPEquiv.lean) | — |
| [softmax_flaggems](../../bench/tritonbench_g/softmax_flaggems/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/softmax_flaggems/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [softmax_optimize](../../bench/tritonbench_g/softmax_optimize/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/softmax_optimize/Proofs/FPEquiv.lean) | 循环安全与 frame |
| [softmax_reducev](../../bench/tritonbench_g/softmax_reducev/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/softmax_reducev/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [softmax_triton1](../../bench/tritonbench_g/softmax_triton1/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/softmax_triton1/Proofs/FPEquiv.lean) | 数值规则及守卫 |
| [softmax_triton2](../../bench/tritonbench_g/softmax_triton2/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/softmax_triton2/Proofs/FPEquiv.lean) | 数值规则及守卫 |
| [softmax_triton3](../../bench/tritonbench_g/softmax_triton3/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/softmax_triton3/Proofs/FPEquiv.lean) | 数值规则及守卫 |
| [square_matrix](../../bench/tritonbench_g/square_matrix/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/square_matrix/Proofs/FPEquiv.lean) | — |
| [swiglu_backward](../../bench/tritonbench_g/swiglu_backward/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/swiglu_backward/Proofs/FPEquiv.lean) | — |
| [swiglu_fwd](../../bench/tritonbench_g/swiglu_fwd/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/swiglu_fwd/Proofs/FPEquiv.lean) | — |
| [swiglu_triton](../../bench/tritonbench_g/swiglu_triton/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/swiglu_triton/Proofs/FPEquiv.lean) | — |
| [token_attn_llama2](../../bench/tritonbench_g/token_attn_llama2/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/token_attn_llama2/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [token_attn_mistral](../../bench/tritonbench_g/token_attn_mistral/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/token_attn_mistral/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [token_attn_reduceV](../../bench/tritonbench_g/token_attn_reduceV/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/token_attn_reduceV/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [token_softmax_bloom](../../bench/tritonbench_g/token_softmax_bloom/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/token_softmax_bloom/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [token_softmax_llama](../../bench/tritonbench_g/token_softmax_llama/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/token_softmax_llama/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [triton_argmax](../../bench/tritonbench_g/triton_argmax/Proofs/OPEN.md) | 2 | OPEN | [—](../../bench/tritonbench_g/triton_argmax/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [triton_attention](../../bench/tritonbench_g/triton_attention/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/triton_attention/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [triton_conv2d_fwd](../../bench/tritonbench_g/triton_conv2d_fwd/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/triton_conv2d_fwd/Proofs/FPEquiv.lean) | 执行语义/IO 连接 + 序列化 |
| [triton_linear_activation](../../bench/tritonbench_g/triton_linear_activation/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/triton_linear_activation/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [triton_matmul](../../bench/tritonbench_g/triton_matmul/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/triton_matmul/Proofs/FPEquiv.lean) | 后端模型/IO 连接 + 序列化 |
| [triton_mul2](../../bench/tritonbench_g/triton_mul2/Proofs/OPEN.md) | 2 | 等价 | [`equivalence`, `equivalence`](../../bench/tritonbench_g/triton_mul2/Proofs/FPEquiv.lean) | — |
| [triton_softmax](../../bench/tritonbench_g/triton_softmax/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/triton_softmax/Proofs/FPEquiv.lean) | 后端模型/IO 连接 |
| [uniform_sampling](../../bench/tritonbench_g/uniform_sampling/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/uniform_sampling/Proofs/FPEquiv.lean) | — |
| [var_len_copy](../../bench/tritonbench_g/var_len_copy/Proofs/OPEN.md) | 1 | OPEN | [—](../../bench/tritonbench_g/var_len_copy/Proofs/FPEquiv.lean) | 执行语义/IO 连接 |
| [vector_addition](../../bench/tritonbench_g/vector_addition/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/vector_addition/Proofs/FPEquiv.lean) | — |
| [vector_addition_custom](../../bench/tritonbench_g/vector_addition_custom/Proofs/OPEN.md) | 1 | 等价 | [`equivalence`](../../bench/tritonbench_g/vector_addition_custom/Proofs/FPEquiv.lean) | — |

范围说明和具体输入/IO/数值/序列化缺口见各任务 `Proofs/OPEN.md`；已证任务保留原公开范围。

## 本轮批次与验证

| 草稿 PR | 本批新增结果 | 说明 |
|---|---|---|
| [#14](https://github.com/VeriInfra-Lab/VeriTileBench/pull/14) | 6 等价；`add_value` 条件定理，仍 OPEN | 单 launch；新增 `MaskedBinaryAdd.lean` |
| [#15](https://github.com/VeriInfra-Lab/VeriTileBench/pull/15) | 5 等价 | 其中 `triton_mul2` 两种公开入口均证明 |
| [#16](https://github.com/VeriInfra-Lab/VeriTileBench/pull/16) | 通用桥 | `StrictLaunches.lean`：两个独立的允许序列化、实际参数与 IO |
| [#17](https://github.com/VeriInfra-Lab/VeriTileBench/pull/17) | 6 等价 | 包含任意顺序的完整 L2 row grid |
| [#19](https://github.com/VeriInfra-Lab/VeriTileBench/pull/19) | 5 等价 | 完整二维 SwiGLU、GEGLU、strided L2、cache；新增 `LaunchPermutation.lean` |
| [#20](https://github.com/VeriInfra-Lab/VeriTileBench/pull/20) | 2 等价 | `swiglu_fwd`、`l2_norm_triton2`（后者两个公开方向） |
| [#21](https://github.com/VeriInfra-Lab/VeriTileBench/pull/21) | 1 等价 | `layer_norm_ops` 正反向两个公开方向 |

本轮 25 个已证任务全部实际执行 `taskset -c 16-31 nice lake build bench.tritonbench_g.<task>.Proofs.FPEquiv`（分批）：所有最终批次退出码均为 0。公开声明与合法输入见证均通过 `#axiomsClean`；未添加数值规则。`add_value` 的条件结果同样已编译，但不算无条件结论。`python3 -B -m unittest discover -s tests/python`（790 项）、`bash scripts/bench/audit_tritonbench_g.sh --source-only`、`python3 -B scripts/bench/check_imported_kernel_review.py`、`python3 -B scripts/bench/ci.py checks` 最终均为 rc=0，其中一次 CI 本地运行曾遇到超时子进程测试的 `ProcessLookupError`，原样重跑通过，没有修改测试或记录。GitHub affected proof replays 尚未全部通过，不能将草稿 PR 视为已验收或 main 已收录。

142 个 OPEN 的源级主要缺口：101 个涉及序列化与 IO/model 连接、33 个涉及执行/后端与 IO 连接、6 个涉及数值规则/守卫或舍入 slot、1 个需要整表反例模型连接、1 个需要循环安全及 frame。该分类仅用于后续工作安排，并不主张这些任务不可证明。旧源码、公开命题、RealCorrect 与 Legacy 都未改变。
