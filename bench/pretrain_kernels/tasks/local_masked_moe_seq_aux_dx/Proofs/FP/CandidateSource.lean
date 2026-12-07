import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward
open VeriTile Triton
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 16000000

def candidate0 : ComputeKernel :=
  let candidate_literal_nan_ptr : RegionName := "candidate_literal_nan"
  triton {
    r0_z = tl.arange($(1))
    r0_value = tl.bitcast(tl.cast($(2143289344), tl.uint32), tl.float32)
    tl.store($(candidate_literal_nan_ptr) + r0_z, r0_value)
  }

def candidate1 : ComputeKernel :=
  let constantf1ebabb642_ptr : RegionName := "constantf1ebabb642"
  let candidate_vge_ptr : RegionName := "candidate_vge"
  triton {
    r1_z = tl.arange($(32))
    r1_value = (tl.cast((r1_z % $(8)), tl.int64) >= tl.load($(constantf1ebabb642_ptr) + ((r1_z / $(8)) % $(4)), dtype=tl.int64))
    r1_value = tl.broadcast_to(r1_value, [$(32)])
    tl.store($(candidate_vge_ptr) + r1_z, r1_value)
  }

def candidate2 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  triton {
    r2_z = tl.arange($(512))
    r2_value = tl.load($(input0_ptr) + ((((r2_z / $(16)) % $(32)) * $(16)) + (r2_z % $(16))), dtype=tl.bfloat16)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(512)])
    tl.store($(candidate_vto_copy_ptr) + r2_z, r2_value)
  }

def candidate3 : ComputeKernel :=
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  let candidate_vsigmoid_ptr : RegionName := "candidate_vsigmoid"
  triton {
    r3_z = tl.arange($(512))
    r3_value = tl.sigmoid(tl.load($(candidate_vto_copy_ptr) + ((((r3_z / $(16)) % $(32)) * $(16)) + (r3_z % $(16))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(512)])
    tl.store($(candidate_vsigmoid_ptr) + r3_z, r3_value)
  }

def candidate4 : ComputeKernel :=
  let candidate_vsigmoid_ptr : RegionName := "candidate_vsigmoid"
  let candidate_vsum_1_ptr : RegionName := "candidate_vsum_1"
  triton {
    r4_z = tl.arange($(32))
    r4_lane = tl.arange($(16))
    r4_value = tl.sum(tl.load($(candidate_vsigmoid_ptr) + ((r4_z[:, None] * $(16)) + r4_lane[None, :]), dtype=tl.float32), axis=1)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(32)])
    tl.store($(candidate_vsum_1_ptr) + r4_z, r4_value)
  }

def candidate5 : ComputeKernel :=
  let candidate_vsum_1_ptr : RegionName := "candidate_vsum_1"
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  triton {
    r5_z = tl.arange($(32))
    r5_value = (tl.load($(candidate_vsum_1_ptr) + r5_z, dtype=tl.float32) + 0.00000000000000000001)
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(32)])
    tl.store($(candidate_vadd_ptr) + r5_z, r5_value)
  }

def candidate6 : ComputeKernel :=
  let candidate_vsigmoid_ptr : RegionName := "candidate_vsigmoid"
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  triton {
    r6_z = tl.arange($(512))
    r6_value = (tl.load($(candidate_vsigmoid_ptr) + ((((r6_z / $(16)) % $(32)) * $(16)) + (r6_z % $(16))), dtype=tl.float32) / tl.load($(candidate_vadd_ptr) + ((r6_z / $(16)) % $(32)), dtype=tl.float32))
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(512)])
    tl.store($(candidate_vdiv_ptr) + r6_z, r6_value)
  }

def candidate7 : ComputeKernel :=
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  let candidate_visnan_ptr : RegionName := "candidate_visnan"
  triton {
    r7_z = tl.arange($(512))
    r7_value = (tl.load($(candidate_vdiv_ptr) + ((((r7_z / $(16)) % $(32)) * $(16)) + (r7_z % $(16))), dtype=tl.float32) != tl.load($(candidate_vdiv_ptr) + ((((r7_z / $(16)) % $(32)) * $(16)) + (r7_z % $(16))), dtype=tl.float32))
    r7_value = tl.broadcast_to(r7_value, [$(512)])
    tl.store($(candidate_visnan_ptr) + r7_z, r7_value)
  }

def candidate8 : ComputeKernel :=
  let candidate_literal_nan_ptr : RegionName := "candidate_literal_nan"
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  let candidate_visnan_ptr : RegionName := "candidate_visnan"
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  triton {
    r8_z = tl.arange($(512))
    r8_value = tl.where(tl.load($(candidate_visnan_ptr) + ((((r8_z / $(16)) % $(32)) * $(16)) + (r8_z % $(16))), dtype=tl.int1), tl.load($(candidate_literal_nan_ptr) + $(0), dtype=tl.float32), tl.load($(candidate_vdiv_ptr) + ((((r8_z / $(16)) % $(32)) * $(16)) + (r8_z % $(16))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(512)])
    tl.store($(candidate_vwhere_ptr) + r8_z, r8_value)
  }

def candidate9 : ComputeKernel :=
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  let candidate_vsort_value_ptr : RegionName := "candidate_vsort_value"
  triton {
    r9_z = tl.arange($(512))
    r9_lane = tl.arange($(16))
    r9_row_values = tl.load($(candidate_vwhere_ptr) + ((((r9_z[:, None] / $(16)) % $(32)) * $(16)) + (r9_lane[None, :] % $(16))), dtype=tl.float32)
    r9_rank = tl.full([$(512), $(16)], $(0), dtype=tl.int64)
    for r9_other in range($(16)) {
      r9_other_value = tl.load($(candidate_vwhere_ptr) + ((((r9_z[:, None] / $(16)) % $(32)) * $(16)) + (r9_other % $(16))), dtype=tl.float32)
      r9_other_nan = r9_other_value != r9_other_value
      r9_row_nan = r9_row_values != r9_row_values
      r9_strict = (r9_other_nan & (~r9_row_nan)) | (((~r9_other_nan) & (~r9_row_nan)) & (r9_other_value > r9_row_values))
      r9_equal = (r9_other_nan & r9_row_nan) | (r9_other_value == r9_row_values)
      r9_rank = r9_rank + tl.where(r9_strict | (r9_equal & (r9_other < r9_lane[None, :])), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r9_selected = r9_rank == tl.cast((r9_z % $(16))[:, None], tl.int64)
    r9_value = tl.full([$(512)], $(0), dtype=tl.int64)
    for r9_cutoff in range($(16)) {
      r9_value = r9_value + tl.cast(tl.sum(r9_selected & (r9_lane[None, :] > r9_cutoff), axis=1), tl.int64)
    }
    r9_value = tl.load($(candidate_vwhere_ptr) + ((((r9_z / $(16)) % $(32)) * $(16)) + (tl.cast(r9_value, tl.uint32) % $(16))), dtype=tl.float32)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(512)])
    tl.store($(candidate_vsort_value_ptr) + r9_z, r9_value)
  }

def candidate10 : ComputeKernel :=
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  let candidate_vsort_index_ptr : RegionName := "candidate_vsort_index"
  triton {
    r10_z = tl.arange($(512))
    r10_lane = tl.arange($(16))
    r10_row_values = tl.load($(candidate_vwhere_ptr) + ((((r10_z[:, None] / $(16)) % $(32)) * $(16)) + (r10_lane[None, :] % $(16))), dtype=tl.float32)
    r10_rank = tl.full([$(512), $(16)], $(0), dtype=tl.int64)
    for r10_other in range($(16)) {
      r10_other_value = tl.load($(candidate_vwhere_ptr) + ((((r10_z[:, None] / $(16)) % $(32)) * $(16)) + (r10_other % $(16))), dtype=tl.float32)
      r10_other_nan = r10_other_value != r10_other_value
      r10_row_nan = r10_row_values != r10_row_values
      r10_strict = (r10_other_nan & (~r10_row_nan)) | (((~r10_other_nan) & (~r10_row_nan)) & (r10_other_value > r10_row_values))
      r10_equal = (r10_other_nan & r10_row_nan) | (r10_other_value == r10_row_values)
      r10_rank = r10_rank + tl.where(r10_strict | (r10_equal & (r10_other < r10_lane[None, :])), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r10_selected = r10_rank == tl.cast((r10_z % $(16))[:, None], tl.int64)
    r10_value = tl.full([$(512)], $(0), dtype=tl.int64)
    for r10_cutoff in range($(16)) {
      r10_value = r10_value + tl.cast(tl.sum(r10_selected & (r10_lane[None, :] > r10_cutoff), axis=1), tl.int64)
    }
    r10_value = tl.broadcast_to(r10_value, [$(512)])
    tl.store($(candidate_vsort_index_ptr) + r10_z, r10_value)
  }

def candidate11 : ComputeKernel :=
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  triton {
    r11_z = tl.arange($(512))
    r11_value = tl.full([], $(0), dtype=tl.int64)
    r11_value = tl.broadcast_to(r11_value, [$(512)])
    tl.store($(candidate_vto_copy_1_ptr) + r11_z, r11_value)
  }

def candidate12 : ComputeKernel :=
  let candidate_vsort_index_ptr : RegionName := "candidate_vsort_index"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let candidate_vscatter_ptr : RegionName := "candidate_vscatter"
  triton {
    r12_z = tl.arange($(512))
    r12_value = tl.broadcast_to(tl.load($(candidate_vto_copy_1_ptr) + ((((r12_z / $(16)) % $(32)) * $(16)) + (r12_z % $(16))), dtype=tl.int64), [$(512)])
    for r12_lane in range($(2)) {
      r12_value = tl.where(tl.load($(candidate_vsort_index_ptr) + ((((r12_z / $(16)) % $(32)) * $(16)) + (r12_lane % $(16))), dtype=tl.int64) == tl.cast((r12_z % $(16)), tl.int64), tl.full([], $(1), dtype=tl.int64), r12_value)
    }
    r12_value = tl.broadcast_to(r12_value, [$(512)])
    tl.store($(candidate_vscatter_ptr) + r12_z, r12_value)
  }

def candidate13 : ComputeKernel :=
  let candidate_vscatter_ptr : RegionName := "candidate_vscatter"
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  triton {
    r13_z = tl.arange($(512))
    r13_value = (tl.load($(candidate_vscatter_ptr) + ((((r13_z / $(16)) % $(32)) * $(16)) + (r13_z % $(16))), dtype=tl.int64) != tl.full([], $(0), dtype=tl.int64))
    r13_value = tl.broadcast_to(r13_value, [$(512)])
    tl.store($(candidate_vto_copy_2_ptr) + r13_z, r13_value)
  }

def candidate14 : ComputeKernel :=
  let candidate_vge_ptr : RegionName := "candidate_vge"
  let candidate_vbitwise_not_ptr : RegionName := "candidate_vbitwise_not"
  triton {
    r14_z = tl.arange($(32))
    r14_value = (~tl.load($(candidate_vge_ptr) + ((((r14_z / $(8)) % $(4)) * $(8)) + (r14_z % $(8))), dtype=tl.int1))
    r14_value = tl.broadcast_to(r14_value, [$(32)])
    tl.store($(candidate_vbitwise_not_ptr) + r14_z, r14_value)
  }

def candidate15 : ComputeKernel :=
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  let candidate_vbitwise_not_ptr : RegionName := "candidate_vbitwise_not"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  triton {
    r15_z = tl.arange($(512))
    r15_value = (tl.load($(candidate_vto_copy_2_ptr) + ((((r15_z / $(16)) % $(32)) * $(16)) + (r15_z % $(16))), dtype=tl.int1) & tl.load($(candidate_vbitwise_not_ptr) + ((r15_z / $(16)) % $(32)), dtype=tl.int1))
    r15_value = tl.broadcast_to(r15_value, [$(512)])
    tl.store($(candidate_vmul_ptr) + r15_z, r15_value)
  }

def candidate16 : ComputeKernel :=
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  let candidate_vbitwise_not_ptr : RegionName := "candidate_vbitwise_not"
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  triton {
    r16_z = tl.arange($(512))
    r16_value = (tl.load($(candidate_vdiv_ptr) + ((((r16_z / $(16)) % $(32)) * $(16)) + (r16_z % $(16))), dtype=tl.float32) * tl.where(tl.load($(candidate_vbitwise_not_ptr) + ((r16_z / $(16)) % $(32)), dtype=tl.int1), 1.0, 0.0))
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(512)])
    tl.store($(candidate_vmul_1_ptr) + r16_z, r16_value)
  }

def candidate17 : ComputeKernel :=
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vsum_2_ptr : RegionName := "candidate_vsum_2"
  triton {
    r17_z = tl.arange($(64))
    r17_value = tl.full([$(64)], $(0), dtype=tl.int64)
    for r17_lane in range($(8)) {
      r17_value = r17_value + tl.where(tl.load($(candidate_vmul_ptr) + ((((r17_z / $(16)) % $(4)) * $(128)) + (r17_lane * $(16)) + (r17_z % $(16))), dtype=tl.int1), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r17_value = tl.broadcast_to(r17_value, [$(64)])
    tl.store($(candidate_vsum_2_ptr) + r17_z, r17_value)
  }

def candidate18 : ComputeKernel :=
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  let candidate_vsum_3_ptr : RegionName := "candidate_vsum_3"
  triton {
    r18_z = tl.arange($(64))
    r18_lane = tl.arange($(8))
    r18_value = tl.sum(tl.load($(candidate_vmul_1_ptr) + ((((r18_z[:, None] / $(16)) % $(4)) * $(128)) + (r18_lane[None, :] * $(16)) + (r18_z[:, None] % $(16))), dtype=tl.float32), axis=1)
    r18_value = r18_value.to(tl.float32)
    r18_value = tl.broadcast_to(r18_value, [$(64)])
    tl.store($(candidate_vsum_3_ptr) + r18_z, r18_value)
  }

def candidate19 : ComputeKernel :=
  let candidate_vsum_2_ptr : RegionName := "candidate_vsum_2"
  let candidate_vsum_4_ptr : RegionName := "candidate_vsum_4"
  triton {
    r19_z = tl.arange($(4))
    r19_value = tl.full([$(4)], $(0), dtype=tl.int64)
    for r19_lane in range($(16)) {
      r19_value = r19_value + tl.load($(candidate_vsum_2_ptr) + ((r19_z * $(16)) + r19_lane), dtype=tl.int64)
    }
    r19_value = tl.broadcast_to(r19_value, [$(4)])
    tl.store($(candidate_vsum_4_ptr) + r19_z, r19_value)
  }

def candidate20 : ComputeKernel :=
  let candidate_vsum_4_ptr : RegionName := "candidate_vsum_4"
  let candidate_vfloor_divide_ptr : RegionName := "candidate_vfloor_divide"
  triton {
    r20_z = tl.arange($(4))
    r20_value = (tl.load($(candidate_vsum_4_ptr) + r20_z, dtype=tl.int64) / tl.full([], $(2), dtype=tl.int64))
    r20_value = tl.broadcast_to(r20_value, [$(4)])
    tl.store($(candidate_vfloor_divide_ptr) + r20_z, r20_value)
  }

def candidate21 : ComputeKernel :=
  let candidate_vfloor_divide_ptr : RegionName := "candidate_vfloor_divide"
  let candidate_vclamp_min_ptr : RegionName := "candidate_vclamp_min"
  triton {
    r21_z = tl.arange($(4))
    r21_value = tl.maximum(tl.load($(candidate_vfloor_divide_ptr) + r21_z, dtype=tl.int64), tl.full([], $(1), dtype=tl.int64))
    r21_value = tl.broadcast_to(r21_value, [$(4)])
    tl.store($(candidate_vclamp_min_ptr) + r21_z, r21_value)
  }

def candidate22 : ComputeKernel :=
  let candidate_vsum_2_ptr : RegionName := "candidate_vsum_2"
  let candidate_vsum_3_ptr : RegionName := "candidate_vsum_3"
  let candidate_vmul_2_ptr : RegionName := "candidate_vmul_2"
  triton {
    r22_z = tl.arange($(64))
    r22_value = (tl.load($(candidate_vsum_3_ptr) + ((((r22_z / $(16)) % $(4)) * $(16)) + (r22_z % $(16))), dtype=tl.float32) * tl.toReal(tl.load($(candidate_vsum_2_ptr) + ((((r22_z / $(16)) % $(4)) * $(16)) + (r22_z % $(16))), dtype=tl.int64)))
    r22_value = r22_value.to(tl.float32)
    r22_value = tl.broadcast_to(r22_value, [$(64)])
    tl.store($(candidate_vmul_2_ptr) + r22_z, r22_value)
  }

def candidate23 : ComputeKernel :=
  let candidate_vmul_2_ptr : RegionName := "candidate_vmul_2"
  let candidate_vsum_5_ptr : RegionName := "candidate_vsum_5"
  triton {
    r23_z = tl.arange($(4))
    r23_lane = tl.arange($(16))
    r23_value = tl.sum(tl.load($(candidate_vmul_2_ptr) + ((r23_z[:, None] * $(16)) + r23_lane[None, :]), dtype=tl.float32), axis=1)
    r23_value = r23_value.to(tl.float32)
    r23_value = tl.broadcast_to(r23_value, [$(4)])
    tl.store($(candidate_vsum_5_ptr) + r23_z, r23_value)
  }

def candidate24 : ComputeKernel :=
  let candidate_vclamp_min_ptr : RegionName := "candidate_vclamp_min"
  let candidate_vpow_1_ptr : RegionName := "candidate_vpow_1"
  triton {
    r24_z = tl.arange($(4))
    r24_value = ((tl.load($(candidate_vclamp_min_ptr) + r24_z, dtype=tl.int64)) * (tl.load($(candidate_vclamp_min_ptr) + r24_z, dtype=tl.int64)))
    r24_value = tl.broadcast_to(r24_value, [$(4)])
    tl.store($(candidate_vpow_1_ptr) + r24_z, r24_value)
  }

def candidate25 : ComputeKernel :=
  let candidate_vpow_1_ptr : RegionName := "candidate_vpow_1"
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  triton {
    r25_z = tl.arange($(4))
    r25_value = (tl.load($(candidate_vpow_1_ptr) + r25_z, dtype=tl.int64) * tl.full([], $(2), dtype=tl.int64))
    r25_value = tl.broadcast_to(r25_value, [$(4)])
    tl.store($(candidate_vmul_3_ptr) + r25_z, r25_value)
  }

def candidate26 : ComputeKernel :=
  let candidate_vsum_5_ptr : RegionName := "candidate_vsum_5"
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  let candidate_vdiv_1_ptr : RegionName := "candidate_vdiv_1"
  triton {
    r26_z = tl.arange($(4))
    r26_value = (tl.load($(candidate_vsum_5_ptr) + r26_z, dtype=tl.float32) / tl.toReal(tl.load($(candidate_vmul_3_ptr) + r26_z, dtype=tl.int64)))
    r26_value = r26_value.to(tl.float32)
    r26_value = tl.broadcast_to(r26_value, [$(4)])
    tl.store($(candidate_vdiv_1_ptr) + r26_z, r26_value)
  }

def candidate27 : ComputeKernel :=
  let candidate_vdiv_1_ptr : RegionName := "candidate_vdiv_1"
  let candidate_vmean_ptr : RegionName := "candidate_vmean"
  triton {
    r27_z = tl.arange($(1))
    r27_lane = tl.arange($(4))
    r27_value = (tl.sum(tl.load($(candidate_vdiv_1_ptr) + r27_lane[None, :], dtype=tl.float32), axis=1) / 4.0)
    r27_value = r27_value.to(tl.float32)
    r27_value = tl.broadcast_to(r27_value, [$(1)])
    tl.store($(candidate_vmean_ptr) + r27_z, r27_value)
  }

def candidate28 : ComputeKernel :=
  let candidate_vmean_ptr : RegionName := "candidate_vmean"
  let candidate_vmul_4_ptr : RegionName := "candidate_vmul_4"
  triton {
    r28_z = tl.arange($(1))
    r28_value = (tl.load($(candidate_vmean_ptr) + $(0), dtype=tl.float32) * 2.08)
    r28_value = r28_value.to(tl.float32)
    r28_value = tl.broadcast_to(r28_value, [$(1)])
    tl.store($(candidate_vmul_4_ptr) + r28_z, r28_value)
  }

def candidate29 : ComputeKernel :=
  let candidate_vmul_5_ptr : RegionName := "candidate_vmul_5"
  triton {
    r29_z = tl.arange($(1))
    r29_value = (1.0 * 2.08)
    r29_value = r29_value.to(tl.float32)
    r29_value = tl.broadcast_to(r29_value, [$(1)])
    tl.store($(candidate_vmul_5_ptr) + r29_z, r29_value)
  }

def candidate30 : ComputeKernel :=
  let candidate_vmul_5_ptr : RegionName := "candidate_vmul_5"
  let candidate_vdiv_2_ptr : RegionName := "candidate_vdiv_2"
  triton {
    r30_z = tl.arange($(4))
    r30_value = (tl.load($(candidate_vmul_5_ptr) + $(0), dtype=tl.float32) / 4.0)
    r30_value = r30_value.to(tl.float32)
    r30_value = tl.broadcast_to(r30_value, [$(4)])
    tl.store($(candidate_vdiv_2_ptr) + r30_z, r30_value)
  }

def candidate31 : ComputeKernel :=
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  let candidate_vdiv_2_ptr : RegionName := "candidate_vdiv_2"
  let candidate_vdiv_3_ptr : RegionName := "candidate_vdiv_3"
  triton {
    r31_z = tl.arange($(4))
    r31_value = (tl.load($(candidate_vdiv_2_ptr) + r31_z, dtype=tl.float32) / tl.toReal(tl.load($(candidate_vmul_3_ptr) + r31_z, dtype=tl.int64)))
    r31_value = r31_value.to(tl.float32)
    r31_value = tl.broadcast_to(r31_value, [$(4)])
    tl.store($(candidate_vdiv_3_ptr) + r31_z, r31_value)
  }

def candidate32 : ComputeKernel :=
  let candidate_vsum_2_ptr : RegionName := "candidate_vsum_2"
  let candidate_vdiv_3_ptr : RegionName := "candidate_vdiv_3"
  let candidate_vmul_6_ptr : RegionName := "candidate_vmul_6"
  triton {
    r32_z = tl.arange($(64))
    r32_value = (tl.load($(candidate_vdiv_3_ptr) + ((r32_z / $(16)) % $(4)), dtype=tl.float32) * tl.toReal(tl.load($(candidate_vsum_2_ptr) + ((((r32_z / $(16)) % $(4)) * $(16)) + (r32_z % $(16))), dtype=tl.int64)))
    r32_value = r32_value.to(tl.float32)
    r32_value = tl.broadcast_to(r32_value, [$(64)])
    tl.store($(candidate_vmul_6_ptr) + r32_z, r32_value)
  }

def candidate33 : ComputeKernel :=
  let candidate_vbitwise_not_ptr : RegionName := "candidate_vbitwise_not"
  let candidate_vmul_6_ptr : RegionName := "candidate_vmul_6"
  let candidate_vmul_7_ptr : RegionName := "candidate_vmul_7"
  triton {
    r33_z = tl.arange($(512))
    r33_value = (tl.load($(candidate_vmul_6_ptr) + ((((((((r33_z / $(16)) % $(32)) * $(16)) + (r33_z % $(16))) / $(128)) % $(4)) * $(16)) + (r33_z % $(16))), dtype=tl.float32) * tl.where(tl.load($(candidate_vbitwise_not_ptr) + ((r33_z / $(16)) % $(32)), dtype=tl.int1), 1.0, 0.0))
    r33_value = r33_value.to(tl.float32)
    r33_value = tl.broadcast_to(r33_value, [$(512)])
    tl.store($(candidate_vmul_7_ptr) + r33_z, r33_value)
  }

def candidate34 : ComputeKernel :=
  let candidate_vsigmoid_ptr : RegionName := "candidate_vsigmoid"
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  let candidate_vdiv_4_ptr : RegionName := "candidate_vdiv_4"
  triton {
    r34_z = tl.arange($(512))
    r34_value = (tl.load($(candidate_vsigmoid_ptr) + ((((r34_z / $(16)) % $(32)) * $(16)) + (r34_z % $(16))), dtype=tl.float32) / tl.load($(candidate_vadd_ptr) + ((r34_z / $(16)) % $(32)), dtype=tl.float32))
    r34_value = r34_value.to(tl.float32)
    r34_value = tl.broadcast_to(r34_value, [$(512)])
    tl.store($(candidate_vdiv_4_ptr) + r34_z, r34_value)
  }

def candidate35 : ComputeKernel :=
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  let candidate_vdiv_4_ptr : RegionName := "candidate_vdiv_4"
  let candidate_vdiv_5_ptr : RegionName := "candidate_vdiv_5"
  triton {
    r35_z = tl.arange($(512))
    r35_value = (tl.load($(candidate_vdiv_4_ptr) + ((((r35_z / $(16)) % $(32)) * $(16)) + (r35_z % $(16))), dtype=tl.float32) / tl.load($(candidate_vadd_ptr) + ((r35_z / $(16)) % $(32)), dtype=tl.float32))
    r35_value = r35_value.to(tl.float32)
    r35_value = tl.broadcast_to(r35_value, [$(512)])
    tl.store($(candidate_vdiv_5_ptr) + r35_z, r35_value)
  }

def candidate36 : ComputeKernel :=
  let candidate_vmul_7_ptr : RegionName := "candidate_vmul_7"
  let candidate_vneg_ptr : RegionName := "candidate_vneg"
  triton {
    r36_z = tl.arange($(512))
    r36_value = -tl.load($(candidate_vmul_7_ptr) + ((((r36_z / $(16)) % $(32)) * $(16)) + (r36_z % $(16))), dtype=tl.float32)
    r36_value = r36_value.to(tl.float32)
    r36_value = tl.broadcast_to(r36_value, [$(512)])
    tl.store($(candidate_vneg_ptr) + r36_z, r36_value)
  }

def candidate37 : ComputeKernel :=
  let candidate_vdiv_5_ptr : RegionName := "candidate_vdiv_5"
  let candidate_vneg_ptr : RegionName := "candidate_vneg"
  let candidate_vmul_8_ptr : RegionName := "candidate_vmul_8"
  triton {
    r37_z = tl.arange($(512))
    r37_value = (tl.load($(candidate_vneg_ptr) + ((((r37_z / $(16)) % $(32)) * $(16)) + (r37_z % $(16))), dtype=tl.float32) * tl.load($(candidate_vdiv_5_ptr) + ((((r37_z / $(16)) % $(32)) * $(16)) + (r37_z % $(16))), dtype=tl.float32))
    r37_value = r37_value.to(tl.float32)
    r37_value = tl.broadcast_to(r37_value, [$(512)])
    tl.store($(candidate_vmul_8_ptr) + r37_z, r37_value)
  }

def candidate38 : ComputeKernel :=
  let candidate_vadd_ptr : RegionName := "candidate_vadd"
  let candidate_vmul_7_ptr : RegionName := "candidate_vmul_7"
  let candidate_vdiv_6_ptr : RegionName := "candidate_vdiv_6"
  triton {
    r38_z = tl.arange($(512))
    r38_value = (tl.load($(candidate_vmul_7_ptr) + ((((r38_z / $(16)) % $(32)) * $(16)) + (r38_z % $(16))), dtype=tl.float32) / tl.load($(candidate_vadd_ptr) + ((r38_z / $(16)) % $(32)), dtype=tl.float32))
    r38_value = r38_value.to(tl.float32)
    r38_value = tl.broadcast_to(r38_value, [$(512)])
    tl.store($(candidate_vdiv_6_ptr) + r38_z, r38_value)
  }

def candidate39 : ComputeKernel :=
  let candidate_vmul_8_ptr : RegionName := "candidate_vmul_8"
  let candidate_vsum_6_ptr : RegionName := "candidate_vsum_6"
  triton {
    r39_z = tl.arange($(32))
    r39_lane = tl.arange($(16))
    r39_value = tl.sum(tl.load($(candidate_vmul_8_ptr) + ((r39_z[:, None] * $(16)) + r39_lane[None, :]), dtype=tl.float32), axis=1)
    r39_value = r39_value.to(tl.float32)
    r39_value = tl.broadcast_to(r39_value, [$(32)])
    tl.store($(candidate_vsum_6_ptr) + r39_z, r39_value)
  }

def candidate40 : ComputeKernel :=
  let candidate_vdiv_6_ptr : RegionName := "candidate_vdiv_6"
  let candidate_vsum_6_ptr : RegionName := "candidate_vsum_6"
  let candidate_vadd_1_ptr : RegionName := "candidate_vadd_1"
  triton {
    r40_z = tl.arange($(512))
    r40_value = (tl.load($(candidate_vdiv_6_ptr) + ((((r40_z / $(16)) % $(32)) * $(16)) + (r40_z % $(16))), dtype=tl.float32) + tl.load($(candidate_vsum_6_ptr) + ((r40_z / $(16)) % $(32)), dtype=tl.float32))
    r40_value = r40_value.to(tl.float32)
    r40_value = tl.broadcast_to(r40_value, [$(512)])
    tl.store($(candidate_vadd_1_ptr) + r40_z, r40_value)
  }

def candidate41 : ComputeKernel :=
  let candidate_vsigmoid_ptr : RegionName := "candidate_vsigmoid"
  let candidate_vadd_1_ptr : RegionName := "candidate_vadd_1"
  let candidate_vsigmoid_backward_ptr : RegionName := "candidate_vsigmoid_backward"
  triton {
    r41_z = tl.arange($(512))
    r41_value = (tl.load($(candidate_vadd_1_ptr) + ((((r41_z / $(16)) % $(32)) * $(16)) + (r41_z % $(16))), dtype=tl.float32) * tl.load($(candidate_vsigmoid_ptr) + ((((r41_z / $(16)) % $(32)) * $(16)) + (r41_z % $(16))), dtype=tl.float32) * ($(1) - tl.load($(candidate_vsigmoid_ptr) + ((((r41_z / $(16)) % $(32)) * $(16)) + (r41_z % $(16))), dtype=tl.float32)))
    r41_value = r41_value.to(tl.float32)
    r41_value = tl.broadcast_to(r41_value, [$(512)])
    tl.store($(candidate_vsigmoid_backward_ptr) + r41_z, r41_value)
  }

def candidate42 : ComputeKernel :=
  let candidate_vsigmoid_backward_ptr : RegionName := "candidate_vsigmoid_backward"
  let candidate_vto_copy_3_ptr : RegionName := "candidate_vto_copy_3"
  triton {
    r42_z = tl.arange($(512))
    r42_value = tl.load($(candidate_vsigmoid_backward_ptr) + ((((r42_z / $(16)) % $(32)) * $(16)) + (r42_z % $(16))), dtype=tl.float32)
    r42_value = r42_value.to(tl.bfloat16)
    r42_value = tl.broadcast_to(r42_value, [$(512)])
    tl.store($(candidate_vto_copy_3_ptr) + r42_z, r42_value)
  }

def candidate43 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let candidate_vto_copy_3_ptr : RegionName := "candidate_vto_copy_3"
  triton {
    z = tl.arange($(512))
    value = tl.load($(candidate_vto_copy_3_ptr) + ((((z / $(16)) % $(32)) * $(16)) + (z % $(16))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(512)])
    tl.store($(out_ptr) + z, value)
  }

theorem candidate_source : VeriTile.Bench.PretrainKernels.local_masked_moe_seq_aux_dx.Kernels.candidate.surfaceBody =
    candidate0.surfaceBody ++
    candidate1.surfaceBody ++
    candidate2.surfaceBody ++
    candidate3.surfaceBody ++
    candidate4.surfaceBody ++
    candidate5.surfaceBody ++
    candidate6.surfaceBody ++
    candidate7.surfaceBody ++
    candidate8.surfaceBody ++
    candidate9.surfaceBody ++
    candidate10.surfaceBody ++
    candidate11.surfaceBody ++
    candidate12.surfaceBody ++
    candidate13.surfaceBody ++
    candidate14.surfaceBody ++
    candidate15.surfaceBody ++
    candidate16.surfaceBody ++
    candidate17.surfaceBody ++
    candidate18.surfaceBody ++
    candidate19.surfaceBody ++
    candidate20.surfaceBody ++
    candidate21.surfaceBody ++
    candidate22.surfaceBody ++
    candidate23.surfaceBody ++
    candidate24.surfaceBody ++
    candidate25.surfaceBody ++
    candidate26.surfaceBody ++
    candidate27.surfaceBody ++
    candidate28.surfaceBody ++
    candidate29.surfaceBody ++
    candidate30.surfaceBody ++
    candidate31.surfaceBody ++
    candidate32.surfaceBody ++
    candidate33.surfaceBody ++
    candidate34.surfaceBody ++
    candidate35.surfaceBody ++
    candidate36.surfaceBody ++
    candidate37.surfaceBody ++
    candidate38.surfaceBody ++
    candidate39.surfaceBody ++
    candidate40.surfaceBody ++
    candidate41.surfaceBody ++
    candidate42.surfaceBody ++
    candidate43.surfaceBody := rfl

#axiomsClean candidate_source
end
end VeriTile.Triton.FP.MaskedSeqAuxBackward
