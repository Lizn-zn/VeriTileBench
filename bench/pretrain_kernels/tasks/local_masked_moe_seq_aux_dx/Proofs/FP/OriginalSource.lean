import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward
open VeriTile Triton
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 16000000

def original0 : ComputeKernel :=
  let literal_nan_ptr : RegionName := "literal_nan"
  triton {
    r0_z = tl.arange($(1))
    r0_value = tl.bitcast(tl.cast($(2143289344), tl.uint32), tl.float32)
    tl.store($(literal_nan_ptr) + r0_z, r0_value)
  }

def original1 : ComputeKernel :=
  let constantf1ebabb642_ptr : RegionName := "constantf1ebabb642"
  let vge_ptr : RegionName := "vge"
  triton {
    r1_z = tl.arange($(32))
    r1_value = (tl.cast((r1_z % $(8)), tl.int64) >= tl.load($(constantf1ebabb642_ptr) + ((r1_z / $(8)) % $(4)), dtype=tl.int64))
    r1_value = tl.broadcast_to(r1_value, [$(32)])
    tl.store($(vge_ptr) + r1_z, r1_value)
  }

def original2 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r2_z = tl.arange($(512))
    r2_value = tl.load($(input0_ptr) + ((((r2_z / $(16)) % $(32)) * $(16)) + (r2_z % $(16))), dtype=tl.bfloat16)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(512)])
    tl.store($(vto_copy_ptr) + r2_z, r2_value)
  }

def original3 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vsigmoid_ptr : RegionName := "vsigmoid"
  triton {
    r3_z = tl.arange($(512))
    r3_value = tl.sigmoid(tl.load($(vto_copy_ptr) + ((((r3_z / $(16)) % $(32)) * $(16)) + (r3_z % $(16))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(512)])
    tl.store($(vsigmoid_ptr) + r3_z, r3_value)
  }

def original4 : ComputeKernel :=
  let vsigmoid_ptr : RegionName := "vsigmoid"
  let vsum_1_ptr : RegionName := "vsum_1"
  triton {
    r4_z = tl.arange($(32))
    r4_lane = tl.arange($(16))
    r4_value = tl.sum(tl.load($(vsigmoid_ptr) + ((r4_z[:, None] * $(16)) + r4_lane[None, :]), dtype=tl.float32), axis=1)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(32)])
    tl.store($(vsum_1_ptr) + r4_z, r4_value)
  }

def original5 : ComputeKernel :=
  let vsum_1_ptr : RegionName := "vsum_1"
  let vadd_ptr : RegionName := "vadd"
  triton {
    r5_z = tl.arange($(32))
    r5_value = (tl.load($(vsum_1_ptr) + r5_z, dtype=tl.float32) + 0.00000000000000000001)
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(32)])
    tl.store($(vadd_ptr) + r5_z, r5_value)
  }

def original6 : ComputeKernel :=
  let vsigmoid_ptr : RegionName := "vsigmoid"
  let vadd_ptr : RegionName := "vadd"
  let vdiv_ptr : RegionName := "vdiv"
  triton {
    r6_z = tl.arange($(512))
    r6_value = (tl.load($(vsigmoid_ptr) + ((((r6_z / $(16)) % $(32)) * $(16)) + (r6_z % $(16))), dtype=tl.float32) / tl.load($(vadd_ptr) + ((r6_z / $(16)) % $(32)), dtype=tl.float32))
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(512)])
    tl.store($(vdiv_ptr) + r6_z, r6_value)
  }

def original7 : ComputeKernel :=
  let vdiv_ptr : RegionName := "vdiv"
  let visnan_ptr : RegionName := "visnan"
  triton {
    r7_z = tl.arange($(512))
    r7_value = (tl.load($(vdiv_ptr) + ((((r7_z / $(16)) % $(32)) * $(16)) + (r7_z % $(16))), dtype=tl.float32) != tl.load($(vdiv_ptr) + ((((r7_z / $(16)) % $(32)) * $(16)) + (r7_z % $(16))), dtype=tl.float32))
    r7_value = tl.broadcast_to(r7_value, [$(512)])
    tl.store($(visnan_ptr) + r7_z, r7_value)
  }

def original8 : ComputeKernel :=
  let literal_nan_ptr : RegionName := "literal_nan"
  let vdiv_ptr : RegionName := "vdiv"
  let visnan_ptr : RegionName := "visnan"
  let vwhere_ptr : RegionName := "vwhere"
  triton {
    r8_z = tl.arange($(512))
    r8_value = tl.where(tl.load($(visnan_ptr) + ((((r8_z / $(16)) % $(32)) * $(16)) + (r8_z % $(16))), dtype=tl.int1), tl.load($(literal_nan_ptr) + $(0), dtype=tl.float32), tl.load($(vdiv_ptr) + ((((r8_z / $(16)) % $(32)) * $(16)) + (r8_z % $(16))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(512)])
    tl.store($(vwhere_ptr) + r8_z, r8_value)
  }

def original9 : ComputeKernel :=
  let vwhere_ptr : RegionName := "vwhere"
  let vsort_value_ptr : RegionName := "vsort_value"
  triton {
    r9_z = tl.arange($(512))
    r9_lane = tl.arange($(16))
    r9_row_values = tl.load($(vwhere_ptr) + ((((r9_z[:, None] / $(16)) % $(32)) * $(16)) + (r9_lane[None, :] % $(16))), dtype=tl.float32)
    r9_rank = tl.full([$(512), $(16)], $(0), dtype=tl.int64)
    for r9_other in range($(16)) {
      r9_other_value = tl.load($(vwhere_ptr) + ((((r9_z[:, None] / $(16)) % $(32)) * $(16)) + (r9_other % $(16))), dtype=tl.float32)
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
    r9_value = tl.load($(vwhere_ptr) + ((((r9_z / $(16)) % $(32)) * $(16)) + (tl.cast(r9_value, tl.uint32) % $(16))), dtype=tl.float32)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(512)])
    tl.store($(vsort_value_ptr) + r9_z, r9_value)
  }

def original10 : ComputeKernel :=
  let vwhere_ptr : RegionName := "vwhere"
  let vsort_index_ptr : RegionName := "vsort_index"
  triton {
    r10_z = tl.arange($(512))
    r10_lane = tl.arange($(16))
    r10_row_values = tl.load($(vwhere_ptr) + ((((r10_z[:, None] / $(16)) % $(32)) * $(16)) + (r10_lane[None, :] % $(16))), dtype=tl.float32)
    r10_rank = tl.full([$(512), $(16)], $(0), dtype=tl.int64)
    for r10_other in range($(16)) {
      r10_other_value = tl.load($(vwhere_ptr) + ((((r10_z[:, None] / $(16)) % $(32)) * $(16)) + (r10_other % $(16))), dtype=tl.float32)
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
    tl.store($(vsort_index_ptr) + r10_z, r10_value)
  }

def original11 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r11_z = tl.arange($(512))
    r11_value = tl.full([], $(0), dtype=tl.int64)
    r11_value = tl.broadcast_to(r11_value, [$(512)])
    tl.store($(vto_copy_1_ptr) + r11_z, r11_value)
  }

def original12 : ComputeKernel :=
  let vsort_index_ptr : RegionName := "vsort_index"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vscatter_ptr : RegionName := "vscatter"
  triton {
    r12_z = tl.arange($(512))
    r12_value = tl.broadcast_to(tl.load($(vto_copy_1_ptr) + ((((r12_z / $(16)) % $(32)) * $(16)) + (r12_z % $(16))), dtype=tl.int64), [$(512)])
    for r12_lane in range($(2)) {
      r12_value = tl.where(tl.load($(vsort_index_ptr) + ((((r12_z / $(16)) % $(32)) * $(16)) + (r12_lane % $(16))), dtype=tl.int64) == tl.cast((r12_z % $(16)), tl.int64), tl.full([], $(1), dtype=tl.int64), r12_value)
    }
    r12_value = tl.broadcast_to(r12_value, [$(512)])
    tl.store($(vscatter_ptr) + r12_z, r12_value)
  }

def original13 : ComputeKernel :=
  let vscatter_ptr : RegionName := "vscatter"
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  triton {
    r13_z = tl.arange($(512))
    r13_value = (tl.load($(vscatter_ptr) + ((((r13_z / $(16)) % $(32)) * $(16)) + (r13_z % $(16))), dtype=tl.int64) != tl.full([], $(0), dtype=tl.int64))
    r13_value = tl.broadcast_to(r13_value, [$(512)])
    tl.store($(vto_copy_2_ptr) + r13_z, r13_value)
  }

def original14 : ComputeKernel :=
  let vge_ptr : RegionName := "vge"
  let vbitwise_not_ptr : RegionName := "vbitwise_not"
  triton {
    r14_z = tl.arange($(32))
    r14_value = (~tl.load($(vge_ptr) + ((((r14_z / $(8)) % $(4)) * $(8)) + (r14_z % $(8))), dtype=tl.int1))
    r14_value = tl.broadcast_to(r14_value, [$(32)])
    tl.store($(vbitwise_not_ptr) + r14_z, r14_value)
  }

def original15 : ComputeKernel :=
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  let vbitwise_not_ptr : RegionName := "vbitwise_not"
  let vbitwise_and_ptr : RegionName := "vbitwise_and"
  triton {
    r15_z = tl.arange($(512))
    r15_value = (tl.load($(vto_copy_2_ptr) + ((((r15_z / $(16)) % $(32)) * $(16)) + (r15_z % $(16))), dtype=tl.int1) & tl.load($(vbitwise_not_ptr) + ((r15_z / $(16)) % $(32)), dtype=tl.int1))
    r15_value = tl.broadcast_to(r15_value, [$(512)])
    tl.store($(vbitwise_and_ptr) + r15_z, r15_value)
  }

def original16 : ComputeKernel :=
  let vdiv_ptr : RegionName := "vdiv"
  let vbitwise_not_ptr : RegionName := "vbitwise_not"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r16_z = tl.arange($(512))
    r16_value = (tl.load($(vdiv_ptr) + ((((r16_z / $(16)) % $(32)) * $(16)) + (r16_z % $(16))), dtype=tl.float32) * tl.where(tl.load($(vbitwise_not_ptr) + ((r16_z / $(16)) % $(32)), dtype=tl.int1), 1.0, 0.0))
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(512)])
    tl.store($(vmul_ptr) + r16_z, r16_value)
  }

def original17 : ComputeKernel :=
  let vbitwise_and_ptr : RegionName := "vbitwise_and"
  let vsum_2_ptr : RegionName := "vsum_2"
  triton {
    r17_z = tl.arange($(64))
    r17_value = tl.full([$(64)], $(0), dtype=tl.int64)
    for r17_lane in range($(8)) {
      r17_value = r17_value + tl.where(tl.load($(vbitwise_and_ptr) + ((((r17_z / $(16)) % $(4)) * $(128)) + (r17_lane * $(16)) + (r17_z % $(16))), dtype=tl.int1), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r17_value = tl.broadcast_to(r17_value, [$(64)])
    tl.store($(vsum_2_ptr) + r17_z, r17_value)
  }

def original18 : ComputeKernel :=
  let vsum_2_ptr : RegionName := "vsum_2"
  let vsum_3_ptr : RegionName := "vsum_3"
  triton {
    r18_z = tl.arange($(4))
    r18_value = tl.full([$(4)], $(0), dtype=tl.int64)
    for r18_lane in range($(16)) {
      r18_value = r18_value + tl.load($(vsum_2_ptr) + ((r18_z * $(16)) + r18_lane), dtype=tl.int64)
    }
    r18_value = tl.broadcast_to(r18_value, [$(4)])
    tl.store($(vsum_3_ptr) + r18_z, r18_value)
  }

def original19 : ComputeKernel :=
  let vsum_3_ptr : RegionName := "vsum_3"
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  triton {
    r19_z = tl.arange($(4))
    r19_value = tl.toReal(tl.load($(vsum_3_ptr) + r19_z, dtype=tl.int64))
    r19_value = r19_value.to(tl.float64)
    r19_value = tl.broadcast_to(r19_value, [$(4)])
    tl.store($(vto_copy_3_ptr) + r19_z, r19_value)
  }

def original20 : ComputeKernel :=
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  let vdiv_1_ptr : RegionName := "vdiv_1"
  triton {
    r20_z = tl.arange($(4))
    r20_value = (tl.load($(vto_copy_3_ptr) + r20_z, dtype=tl.float64) / tl.cast(2.0, tl.float64))
    r20_value = r20_value.to(tl.float64)
    r20_value = tl.broadcast_to(r20_value, [$(4)])
    tl.store($(vdiv_1_ptr) + r20_z, r20_value)
  }

def original21 : ComputeKernel :=
  let vdiv_1_ptr : RegionName := "vdiv_1"
  let vclamp_min_ptr : RegionName := "vclamp_min"
  triton {
    r21_z = tl.arange($(4))
    r21_value = tl.maximum(tl.load($(vdiv_1_ptr) + r21_z, dtype=tl.float64), tl.cast(1.0, tl.float64))
    r21_value = r21_value.to(tl.float64)
    r21_value = tl.broadcast_to(r21_value, [$(4)])
    tl.store($(vclamp_min_ptr) + r21_z, r21_value)
  }

def original22 : ComputeKernel :=
  let vclamp_min_ptr : RegionName := "vclamp_min"
  let vreciprocal_ptr : RegionName := "vreciprocal"
  triton {
    r22_z = tl.arange($(4))
    r22_value = 1.0 / tl.load($(vclamp_min_ptr) + r22_z, dtype=tl.float64)
    r22_value = r22_value.to(tl.float64)
    r22_value = tl.broadcast_to(r22_value, [$(4)])
    tl.store($(vreciprocal_ptr) + r22_z, r22_value)
  }

def original23 : ComputeKernel :=
  let vreciprocal_ptr : RegionName := "vreciprocal"
  let vmul_1_ptr : RegionName := "vmul_1"
  triton {
    r23_z = tl.arange($(4))
    r23_value = (tl.load($(vreciprocal_ptr) + r23_z, dtype=tl.float64) * tl.cast(8.0, tl.float64))
    r23_value = r23_value.to(tl.float64)
    r23_value = tl.broadcast_to(r23_value, [$(4)])
    tl.store($(vmul_1_ptr) + r23_z, r23_value)
  }

def original24 : ComputeKernel :=
  let vmul_1_ptr : RegionName := "vmul_1"
  let vpow_1_ptr : RegionName := "vpow_1"
  triton {
    r24_z = tl.arange($(4))
    r24_value = ((tl.load($(vmul_1_ptr) + r24_z, dtype=tl.float64)) * (tl.load($(vmul_1_ptr) + r24_z, dtype=tl.float64)))
    r24_value = r24_value.to(tl.float64)
    r24_value = tl.broadcast_to(r24_value, [$(4)])
    tl.store($(vpow_1_ptr) + r24_z, r24_value)
  }

def original25 : ComputeKernel :=
  let vpow_1_ptr : RegionName := "vpow_1"
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  triton {
    r25_z = tl.arange($(4))
    r25_value = tl.load($(vpow_1_ptr) + r25_z, dtype=tl.float64)
    r25_value = r25_value.to(tl.float32)
    r25_value = tl.broadcast_to(r25_value, [$(4)])
    tl.store($(vto_copy_4_ptr) + r25_z, r25_value)
  }

def original26 : ComputeKernel :=
  let vsum_2_ptr : RegionName := "vsum_2"
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  let vmul_2_ptr : RegionName := "vmul_2"
  triton {
    r26_z = tl.arange($(64))
    r26_value = (tl.toReal(tl.load($(vsum_2_ptr) + ((((r26_z / $(16)) % $(4)) * $(16)) + (r26_z % $(16))), dtype=tl.int64)) * tl.load($(vto_copy_4_ptr) + ((r26_z / $(16)) % $(4)), dtype=tl.float32))
    r26_value = r26_value.to(tl.float32)
    r26_value = tl.broadcast_to(r26_value, [$(64)])
    tl.store($(vmul_2_ptr) + r26_z, r26_value)
  }

def original27 : ComputeKernel :=
  let vmul_ptr : RegionName := "vmul"
  let vsum_4_ptr : RegionName := "vsum_4"
  triton {
    r27_z = tl.arange($(64))
    r27_lane = tl.arange($(8))
    r27_value = tl.sum(tl.load($(vmul_ptr) + ((((((r27_lane[None, :] * $(64)) + r27_z[:, None]) / $(16)) % $(4)) * $(128)) + (r27_lane[None, :] * $(16)) + (((r27_lane[None, :] * $(64)) + r27_z[:, None]) % $(16))), dtype=tl.float32), axis=1)
    r27_value = r27_value.to(tl.float32)
    r27_value = tl.broadcast_to(r27_value, [$(64)])
    tl.store($(vsum_4_ptr) + r27_z, r27_value)
  }

def original28 : ComputeKernel :=
  let vmul_2_ptr : RegionName := "vmul_2"
  let vsum_4_ptr : RegionName := "vsum_4"
  let vmul_3_ptr : RegionName := "vmul_3"
  triton {
    r28_z = tl.arange($(64))
    r28_value = (tl.load($(vsum_4_ptr) + r28_z, dtype=tl.float32) * tl.load($(vmul_2_ptr) + ((((r28_z / $(16)) % $(4)) * $(16)) + (r28_z % $(16))), dtype=tl.float32))
    r28_value = r28_value.to(tl.float32)
    r28_value = tl.broadcast_to(r28_value, [$(64)])
    tl.store($(vmul_3_ptr) + r28_z, r28_value)
  }

def original29 : ComputeKernel :=
  let vmul_3_ptr : RegionName := "vmul_3"
  let vsum_5_ptr : RegionName := "vsum_5"
  triton {
    r29_z = tl.arange($(1))
    r29_lane = tl.arange($(64))
    r29_value = tl.sum(tl.load($(vmul_3_ptr) + r29_lane[None, :], dtype=tl.float32), axis=1)
    r29_value = r29_value.to(tl.float32)
    r29_value = tl.broadcast_to(r29_value, [$(1)])
    tl.store($(vsum_5_ptr) + r29_z, r29_value)
  }

def original30 : ComputeKernel :=
  let vsum_5_ptr : RegionName := "vsum_5"
  let vmul_4_ptr : RegionName := "vmul_4"
  triton {
    r30_z = tl.arange($(1))
    r30_value = (tl.load($(vsum_5_ptr) + $(0), dtype=tl.float32) * 0.01625)
    r30_value = r30_value.to(tl.float32)
    r30_value = tl.broadcast_to(r30_value, [$(1)])
    tl.store($(vmul_4_ptr) + r30_z, r30_value)
  }

def original31 : ComputeKernel :=
  let vmul_4_ptr : RegionName := "vmul_4"
  let vdiv_2_ptr : RegionName := "vdiv_2"
  triton {
    r31_z = tl.arange($(1))
    r31_value = (tl.load($(vmul_4_ptr) + $(0), dtype=tl.float32) / 4.0)
    r31_value = r31_value.to(tl.float32)
    r31_value = tl.broadcast_to(r31_value, [$(1)])
    tl.store($(vdiv_2_ptr) + r31_z, r31_value)
  }

def original32 : ComputeKernel :=
  let vdiv_3_ptr : RegionName := "vdiv_3"
  triton {
    r32_z = tl.arange($(1))
    r32_value = (1.0 / 4.0)
    r32_value = r32_value.to(tl.float32)
    r32_value = tl.broadcast_to(r32_value, [$(1)])
    tl.store($(vdiv_3_ptr) + r32_z, r32_value)
  }

def original33 : ComputeKernel :=
  let vdiv_3_ptr : RegionName := "vdiv_3"
  let vmul_5_ptr : RegionName := "vmul_5"
  triton {
    r33_z = tl.arange($(1))
    r33_value = (tl.load($(vdiv_3_ptr) + $(0), dtype=tl.float32) * 0.01625)
    r33_value = r33_value.to(tl.float32)
    r33_value = tl.broadcast_to(r33_value, [$(1)])
    tl.store($(vmul_5_ptr) + r33_z, r33_value)
  }

def original34 : ComputeKernel :=
  let vmul_2_ptr : RegionName := "vmul_2"
  let vmul_5_ptr : RegionName := "vmul_5"
  let vmul_6_ptr : RegionName := "vmul_6"
  triton {
    r34_z = tl.arange($(64))
    r34_value = (tl.load($(vmul_5_ptr) + $(0), dtype=tl.float32) * tl.load($(vmul_2_ptr) + ((((r34_z / $(16)) % $(4)) * $(16)) + (r34_z % $(16))), dtype=tl.float32))
    r34_value = r34_value.to(tl.float32)
    r34_value = tl.broadcast_to(r34_value, [$(64)])
    tl.store($(vmul_6_ptr) + r34_z, r34_value)
  }

def original35 : ComputeKernel :=
  let vbitwise_not_ptr : RegionName := "vbitwise_not"
  let vmul_6_ptr : RegionName := "vmul_6"
  let vmul_7_ptr : RegionName := "vmul_7"
  triton {
    r35_z = tl.arange($(512))
    r35_value = (tl.load($(vmul_6_ptr) + ((((((((r35_z / $(16)) % $(32)) * $(16)) + (r35_z % $(16))) / $(128)) % $(4)) * $(16)) + (r35_z % $(16))), dtype=tl.float32) * tl.where(tl.load($(vbitwise_not_ptr) + ((r35_z / $(16)) % $(32)), dtype=tl.int1), 1.0, 0.0))
    r35_value = r35_value.to(tl.float32)
    r35_value = tl.broadcast_to(r35_value, [$(512)])
    tl.store($(vmul_7_ptr) + r35_z, r35_value)
  }

def original36 : ComputeKernel :=
  let vsigmoid_ptr : RegionName := "vsigmoid"
  let vadd_ptr : RegionName := "vadd"
  let vdiv_4_ptr : RegionName := "vdiv_4"
  triton {
    r36_z = tl.arange($(512))
    r36_value = (tl.load($(vsigmoid_ptr) + ((((r36_z / $(16)) % $(32)) * $(16)) + (r36_z % $(16))), dtype=tl.float32) / tl.load($(vadd_ptr) + ((r36_z / $(16)) % $(32)), dtype=tl.float32))
    r36_value = r36_value.to(tl.float32)
    r36_value = tl.broadcast_to(r36_value, [$(512)])
    tl.store($(vdiv_4_ptr) + r36_z, r36_value)
  }

def original37 : ComputeKernel :=
  let vadd_ptr : RegionName := "vadd"
  let vdiv_4_ptr : RegionName := "vdiv_4"
  let vdiv_5_ptr : RegionName := "vdiv_5"
  triton {
    r37_z = tl.arange($(512))
    r37_value = (tl.load($(vdiv_4_ptr) + ((((r37_z / $(16)) % $(32)) * $(16)) + (r37_z % $(16))), dtype=tl.float32) / tl.load($(vadd_ptr) + ((r37_z / $(16)) % $(32)), dtype=tl.float32))
    r37_value = r37_value.to(tl.float32)
    r37_value = tl.broadcast_to(r37_value, [$(512)])
    tl.store($(vdiv_5_ptr) + r37_z, r37_value)
  }

def original38 : ComputeKernel :=
  let vmul_7_ptr : RegionName := "vmul_7"
  let vneg_ptr : RegionName := "vneg"
  triton {
    r38_z = tl.arange($(512))
    r38_value = -tl.load($(vmul_7_ptr) + ((((r38_z / $(16)) % $(32)) * $(16)) + (r38_z % $(16))), dtype=tl.float32)
    r38_value = r38_value.to(tl.float32)
    r38_value = tl.broadcast_to(r38_value, [$(512)])
    tl.store($(vneg_ptr) + r38_z, r38_value)
  }

def original39 : ComputeKernel :=
  let vdiv_5_ptr : RegionName := "vdiv_5"
  let vneg_ptr : RegionName := "vneg"
  let vmul_8_ptr : RegionName := "vmul_8"
  triton {
    r39_z = tl.arange($(512))
    r39_value = (tl.load($(vneg_ptr) + ((((r39_z / $(16)) % $(32)) * $(16)) + (r39_z % $(16))), dtype=tl.float32) * tl.load($(vdiv_5_ptr) + ((((r39_z / $(16)) % $(32)) * $(16)) + (r39_z % $(16))), dtype=tl.float32))
    r39_value = r39_value.to(tl.float32)
    r39_value = tl.broadcast_to(r39_value, [$(512)])
    tl.store($(vmul_8_ptr) + r39_z, r39_value)
  }

def original40 : ComputeKernel :=
  let vadd_ptr : RegionName := "vadd"
  let vmul_7_ptr : RegionName := "vmul_7"
  let vdiv_6_ptr : RegionName := "vdiv_6"
  triton {
    r40_z = tl.arange($(512))
    r40_value = (tl.load($(vmul_7_ptr) + ((((r40_z / $(16)) % $(32)) * $(16)) + (r40_z % $(16))), dtype=tl.float32) / tl.load($(vadd_ptr) + ((r40_z / $(16)) % $(32)), dtype=tl.float32))
    r40_value = r40_value.to(tl.float32)
    r40_value = tl.broadcast_to(r40_value, [$(512)])
    tl.store($(vdiv_6_ptr) + r40_z, r40_value)
  }

def original41 : ComputeKernel :=
  let vmul_8_ptr : RegionName := "vmul_8"
  let vsum_6_ptr : RegionName := "vsum_6"
  triton {
    r41_z = tl.arange($(32))
    r41_lane = tl.arange($(16))
    r41_value = tl.sum(tl.load($(vmul_8_ptr) + ((r41_z[:, None] * $(16)) + r41_lane[None, :]), dtype=tl.float32), axis=1)
    r41_value = r41_value.to(tl.float32)
    r41_value = tl.broadcast_to(r41_value, [$(32)])
    tl.store($(vsum_6_ptr) + r41_z, r41_value)
  }

def original42 : ComputeKernel :=
  let vdiv_6_ptr : RegionName := "vdiv_6"
  let vsum_6_ptr : RegionName := "vsum_6"
  let vadd_1_ptr : RegionName := "vadd_1"
  triton {
    r42_z = tl.arange($(512))
    r42_value = (tl.load($(vdiv_6_ptr) + ((((r42_z / $(16)) % $(32)) * $(16)) + (r42_z % $(16))), dtype=tl.float32) + tl.load($(vsum_6_ptr) + ((r42_z / $(16)) % $(32)), dtype=tl.float32))
    r42_value = r42_value.to(tl.float32)
    r42_value = tl.broadcast_to(r42_value, [$(512)])
    tl.store($(vadd_1_ptr) + r42_z, r42_value)
  }

def original43 : ComputeKernel :=
  let vsigmoid_ptr : RegionName := "vsigmoid"
  let vadd_1_ptr : RegionName := "vadd_1"
  let vsigmoid_backward_ptr : RegionName := "vsigmoid_backward"
  triton {
    r43_z = tl.arange($(512))
    r43_value = (tl.load($(vadd_1_ptr) + ((((r43_z / $(16)) % $(32)) * $(16)) + (r43_z % $(16))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r43_z / $(16)) % $(32)) * $(16)) + (r43_z % $(16))), dtype=tl.float32) * ($(1) - tl.load($(vsigmoid_ptr) + ((((r43_z / $(16)) % $(32)) * $(16)) + (r43_z % $(16))), dtype=tl.float32)))
    r43_value = r43_value.to(tl.float32)
    r43_value = tl.broadcast_to(r43_value, [$(512)])
    tl.store($(vsigmoid_backward_ptr) + r43_z, r43_value)
  }

def original44 : ComputeKernel :=
  let vsigmoid_backward_ptr : RegionName := "vsigmoid_backward"
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  triton {
    r44_z = tl.arange($(512))
    r44_value = tl.load($(vsigmoid_backward_ptr) + ((((r44_z / $(16)) % $(32)) * $(16)) + (r44_z % $(16))), dtype=tl.float32)
    r44_value = r44_value.to(tl.bfloat16)
    r44_value = tl.broadcast_to(r44_value, [$(512)])
    tl.store($(vto_copy_5_ptr) + r44_z, r44_value)
  }

def original45 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  triton {
    z = tl.arange($(512))
    value = tl.load($(vto_copy_5_ptr) + ((((z / $(16)) % $(32)) * $(16)) + (z % $(16))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(512)])
    tl.store($(out_ptr) + z, value)
  }

theorem original_source : VeriTile.Bench.PretrainKernels.local_masked_moe_seq_aux_dx.Kernels.original.surfaceBody =
    original0.surfaceBody ++
    original1.surfaceBody ++
    original2.surfaceBody ++
    original3.surfaceBody ++
    original4.surfaceBody ++
    original5.surfaceBody ++
    original6.surfaceBody ++
    original7.surfaceBody ++
    original8.surfaceBody ++
    original9.surfaceBody ++
    original10.surfaceBody ++
    original11.surfaceBody ++
    original12.surfaceBody ++
    original13.surfaceBody ++
    original14.surfaceBody ++
    original15.surfaceBody ++
    original16.surfaceBody ++
    original17.surfaceBody ++
    original18.surfaceBody ++
    original19.surfaceBody ++
    original20.surfaceBody ++
    original21.surfaceBody ++
    original22.surfaceBody ++
    original23.surfaceBody ++
    original24.surfaceBody ++
    original25.surfaceBody ++
    original26.surfaceBody ++
    original27.surfaceBody ++
    original28.surfaceBody ++
    original29.surfaceBody ++
    original30.surfaceBody ++
    original31.surfaceBody ++
    original32.surfaceBody ++
    original33.surfaceBody ++
    original34.surfaceBody ++
    original35.surfaceBody ++
    original36.surfaceBody ++
    original37.surfaceBody ++
    original38.surfaceBody ++
    original39.surfaceBody ++
    original40.surfaceBody ++
    original41.surfaceBody ++
    original42.surfaceBody ++
    original43.surfaceBody ++
    original44.surfaceBody ++
    original45.surfaceBody := rfl

#axiomsClean original_source
end
end VeriTile.Triton.FP.MaskedSeqAuxBackward
