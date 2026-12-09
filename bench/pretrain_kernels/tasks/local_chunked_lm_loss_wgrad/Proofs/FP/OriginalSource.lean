import bench.pretrain_kernels.tasks.local_chunked_lm_loss_wgrad.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.ChunkedLM.WGrad
open VeriTile Triton
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 16000000

def original0 : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r0_z = tl.arange($(65536))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(64)) % $(1024)) * $(64)) + (r0_z % $(64))), dtype=tl.bfloat16) * tl.cast(0.05, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(65536)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
  }

def original1 : ComputeKernel :=
  let parameter2_ptr : RegionName := "parameter2"
  let vgt_ptr : RegionName := "vgt"
  triton {
    r1_z = tl.arange($(320))
    r1_value = (tl.load($(parameter2_ptr) + r1_z, dtype=tl.float32) > 0.3)
    r1_value = tl.broadcast_to(r1_value, [$(320)])
    tl.store($(vgt_ptr) + r1_z, r1_value)
  }

def original2 : ComputeKernel :=
  let vgt_ptr : RegionName := "vgt"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r2_z = tl.arange($(320))
    r2_value = tl.where(tl.load($(vgt_ptr) + r2_z, dtype=tl.int1), 1.0, 0.0)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(320)])
    tl.store($(vto_copy_ptr) + r2_z, r2_value)
  }

def original3 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vmul_ptr : RegionName := "vmul"
  let vmm_ptr : RegionName := "vmm"
  triton {
    r3_row = tl.arange($(320))
    r3_col = tl.arange($(1024))
    r3_lane = tl.arange($(64))
    r3_left = tl.load($(input0_ptr) + (((r3_row[:, None] % $(320)) * $(64)) + (r3_lane[None, :] % $(64))), dtype=tl.bfloat16)
    r3_right = tl.load($(vmul_ptr) + (((r3_col[None, :] % $(1024)) * $(64)) + (r3_lane[:, None] % $(64))), dtype=tl.bfloat16)
    r3_value = tl.dot(r3_left, r3_right)
    r3_value = r3_value.to(tl.bfloat16)
    tl.store($(vmm_ptr) + ((r3_row[:, None] * $(1024)) + r3_col[None, :]), r3_value)
  }

def original4 : ComputeKernel :=
  let vmm_ptr : RegionName := "vmm"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r4_z = tl.arange($(327680))
    r4_value = tl.load($(vmm_ptr) + ((((r4_z / $(1024)) % $(320)) * $(1024)) + (r4_z % $(1024))), dtype=tl.bfloat16)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(327680)])
    tl.store($(vto_copy_1_ptr) + r4_z, r4_value)
  }

def original5 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmax_1_value_ptr : RegionName := "vmax_1_value"
  triton {
    r5_z = tl.arange($(320))
    r5_lane = tl.arange($(1024))
    r5_row_values = tl.load($(vto_copy_1_ptr) + ((r5_z[:, None] * $(1024)) + (r5_lane[None, :] % $(1024))), dtype=tl.float32)
    r5_value = tl.max(r5_row_values, axis=1)
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(320)])
    tl.store($(vmax_1_value_ptr) + r5_z, r5_value)
  }

def original6 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmax_1_index_ptr : RegionName := "vmax_1_index"
  triton {
    r6_z = tl.arange($(320))
    r6_lane = tl.arange($(1024))
    r6_row_values = tl.load($(vto_copy_1_ptr) + ((r6_z[:, None] * $(1024)) + (r6_lane[None, :] % $(1024))), dtype=tl.float32)
    r6_value = tl.argmax(r6_row_values, axis=1)
    r6_value = tl.cast(r6_value, tl.int64)
    r6_value = tl.broadcast_to(r6_value, [$(320)])
    tl.store($(vmax_1_index_ptr) + r6_z, r6_value)
  }

def original7 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmax_1_value_ptr : RegionName := "vmax_1_value"
  let vsub_ptr : RegionName := "vsub"
  triton {
    r7_z = tl.arange($(327680))
    r7_value = (tl.load($(vto_copy_1_ptr) + ((((r7_z / $(1024)) % $(320)) * $(1024)) + (r7_z % $(1024))), dtype=tl.float32) - tl.load($(vmax_1_value_ptr) + ((r7_z / $(1024)) % $(320)), dtype=tl.float32))
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(327680)])
    tl.store($(vsub_ptr) + r7_z, r7_value)
  }

def original8 : ComputeKernel :=
  let vsub_ptr : RegionName := "vsub"
  let vexp_ptr : RegionName := "vexp"
  triton {
    r8_z = tl.arange($(327680))
    r8_value = tl.exp(tl.load($(vsub_ptr) + ((((r8_z / $(1024)) % $(320)) * $(1024)) + (r8_z % $(1024))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(327680)])
    tl.store($(vexp_ptr) + r8_z, r8_value)
  }

def original9 : ComputeKernel :=
  let vexp_ptr : RegionName := "vexp"
  let vsum_1_ptr : RegionName := "vsum_1"
  triton {
    r9_z = tl.arange($(320))
    r9_lane = tl.arange($(1024))
    r9_value = tl.sum(tl.load($(vexp_ptr) + ((r9_z[:, None] * $(1024)) + r9_lane[None, :]), dtype=tl.float32), axis=1)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(320)])
    tl.store($(vsum_1_ptr) + r9_z, r9_value)
  }

def original10 : ComputeKernel :=
  let input1_ptr : RegionName := "input1"
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  triton {
    r10_z = tl.arange($(1))
    r10_value = tl.load($(input1_ptr) + $(0), dtype=tl.bfloat16)
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(1)])
    tl.store($(vto_copy_2_ptr) + r10_z, r10_value)
  }

def original11 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vto_copy_2_ptr : RegionName := "vto_copy_2"
  let vmul_2_ptr : RegionName := "vmul_2"
  triton {
    r11_z = tl.arange($(320))
    r11_value = (tl.load($(vto_copy_2_ptr) + $(0), dtype=tl.float32) * tl.load($(vto_copy_ptr) + r11_z, dtype=tl.float32))
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(320)])
    tl.store($(vmul_2_ptr) + r11_z, r11_value)
  }

def original12 : ComputeKernel :=
  let vmul_2_ptr : RegionName := "vmul_2"
  let vneg_1_ptr : RegionName := "vneg_1"
  triton {
    r12_z = tl.arange($(320))
    r12_value = -tl.load($(vmul_2_ptr) + r12_z, dtype=tl.float32)
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(320)])
    tl.store($(vneg_1_ptr) + r12_z, r12_value)
  }

def original13 : ComputeKernel :=
  let vneg_1_ptr : RegionName := "vneg_1"
  let vneg_2_ptr : RegionName := "vneg_2"
  triton {
    r13_z = tl.arange($(320))
    r13_value = -tl.load($(vneg_1_ptr) + r13_z, dtype=tl.float32)
    r13_value = r13_value.to(tl.float32)
    r13_value = tl.broadcast_to(r13_value, [$(320)])
    tl.store($(vneg_2_ptr) + r13_z, r13_value)
  }

def original14 : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vmax_1_value_ptr : RegionName := "vmax_1_value"
  let vsub_3_ptr : RegionName := "vsub_3"
  triton {
    r14_z = tl.arange($(327680))
    r14_value = (tl.load($(vto_copy_1_ptr) + ((((r14_z / $(1024)) % $(320)) * $(1024)) + (r14_z % $(1024))), dtype=tl.float32) - tl.load($(vmax_1_value_ptr) + ((r14_z / $(1024)) % $(320)), dtype=tl.float32))
    r14_value = r14_value.to(tl.float32)
    r14_value = tl.broadcast_to(r14_value, [$(327680)])
    tl.store($(vsub_3_ptr) + r14_z, r14_value)
  }

def original15 : ComputeKernel :=
  let vsub_3_ptr : RegionName := "vsub_3"
  let vexp_1_ptr : RegionName := "vexp_1"
  triton {
    r15_z = tl.arange($(327680))
    r15_value = tl.exp(tl.load($(vsub_3_ptr) + ((((r15_z / $(1024)) % $(320)) * $(1024)) + (r15_z % $(1024))), dtype=tl.float32))
    r15_value = r15_value.to(tl.float32)
    r15_value = tl.broadcast_to(r15_value, [$(327680)])
    tl.store($(vexp_1_ptr) + r15_z, r15_value)
  }

def original16 : ComputeKernel :=
  let vsum_1_ptr : RegionName := "vsum_1"
  let vneg_2_ptr : RegionName := "vneg_2"
  let vdiv_ptr : RegionName := "vdiv"
  triton {
    r16_z = tl.arange($(320))
    r16_value = (tl.load($(vneg_2_ptr) + r16_z, dtype=tl.float32) / tl.load($(vsum_1_ptr) + r16_z, dtype=tl.float32))
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(320)])
    tl.store($(vdiv_ptr) + r16_z, r16_value)
  }

def original17 : ComputeKernel :=
  let vexp_1_ptr : RegionName := "vexp_1"
  let vdiv_ptr : RegionName := "vdiv"
  let vmul_3_ptr : RegionName := "vmul_3"
  triton {
    r17_z = tl.arange($(327680))
    r17_value = (tl.load($(vdiv_ptr) + ((r17_z / $(1024)) % $(320)), dtype=tl.float32) * tl.load($(vexp_1_ptr) + ((((r17_z / $(1024)) % $(320)) * $(1024)) + (r17_z % $(1024))), dtype=tl.float32))
    r17_value = r17_value.to(tl.float32)
    r17_value = tl.broadcast_to(r17_value, [$(327680)])
    tl.store($(vmul_3_ptr) + r17_z, r17_value)
  }

def original18 : ComputeKernel :=
  let vmul_3_ptr : RegionName := "vmul_3"
  let vneg_3_ptr : RegionName := "vneg_3"
  triton {
    r18_z = tl.arange($(327680))
    r18_value = -tl.load($(vmul_3_ptr) + ((((r18_z / $(1024)) % $(320)) * $(1024)) + (r18_z % $(1024))), dtype=tl.float32)
    r18_value = r18_value.to(tl.float32)
    r18_value = tl.broadcast_to(r18_value, [$(327680)])
    tl.store($(vneg_3_ptr) + r18_z, r18_value)
  }

def original19 : ComputeKernel :=
  let vneg_3_ptr : RegionName := "vneg_3"
  let vsum_4_ptr : RegionName := "vsum_4"
  triton {
    r19_z = tl.arange($(320))
    r19_lane = tl.arange($(1024))
    r19_value = tl.sum(tl.load($(vneg_3_ptr) + ((r19_z[:, None] * $(1024)) + r19_lane[None, :]), dtype=tl.float32), axis=1)
    r19_value = r19_value.to(tl.float32)
    r19_value = tl.broadcast_to(r19_value, [$(320)])
    tl.store($(vsum_4_ptr) + r19_z, r19_value)
  }

def original20 : ComputeKernel :=
  let vneg_2_ptr : RegionName := "vneg_2"
  let vsum_4_ptr : RegionName := "vsum_4"
  let vadd_ptr : RegionName := "vadd"
  triton {
    r20_z = tl.arange($(320))
    r20_value = (tl.load($(vneg_2_ptr) + r20_z, dtype=tl.float32) + tl.load($(vsum_4_ptr) + r20_z, dtype=tl.float32))
    r20_value = r20_value.to(tl.float32)
    r20_value = tl.broadcast_to(r20_value, [$(320)])
    tl.store($(vadd_ptr) + r20_z, r20_value)
  }

def original21 : ComputeKernel :=
  let vneg_3_ptr : RegionName := "vneg_3"
  let vneg_4_ptr : RegionName := "vneg_4"
  triton {
    r21_z = tl.arange($(327680))
    r21_value = -tl.load($(vneg_3_ptr) + ((((r21_z / $(1024)) % $(320)) * $(1024)) + (r21_z % $(1024))), dtype=tl.float32)
    r21_value = r21_value.to(tl.float32)
    r21_value = tl.broadcast_to(r21_value, [$(327680)])
    tl.store($(vneg_4_ptr) + r21_z, r21_value)
  }

def original22 : ComputeKernel :=
  let vneg_1_ptr : RegionName := "vneg_1"
  let vscatter_add_ptr : RegionName := "vscatter_add"
  triton {
    r22_z = tl.arange($(320))
    r22_value = tl.broadcast_to(0.0, [$(320)])
    for r22_lane in range($(1)) {
      r22_value = tl.where(tl.full([], $(0), dtype=tl.int64) == tl.cast($(0), tl.int64), (r22_value + tl.load($(vneg_1_ptr) + ((r22_z + r22_lane) % $(320)), dtype=tl.float32)), r22_value)
    }
    r22_value = r22_value.to(tl.float32)
    r22_value = tl.broadcast_to(r22_value, [$(320)])
    tl.store($(vscatter_add_ptr) + r22_z, r22_value)
  }

def original23 : ComputeKernel :=
  let parameter1_ptr : RegionName := "parameter1"
  let vneg_4_ptr : RegionName := "vneg_4"
  let vgather_1_ptr : RegionName := "vgather_1"
  triton {
    r23_z = tl.arange($(320))
    r23_value = tl.load($(vneg_4_ptr) + ((r23_z * $(1024)) + (tl.load($(parameter1_ptr) + r23_z, dtype=tl.int64) % $(1024))), dtype=tl.float32)
    r23_value = r23_value.to(tl.float32)
    r23_value = tl.broadcast_to(r23_value, [$(320)])
    tl.store($(vgather_1_ptr) + r23_z, r23_value)
  }

def original24 : ComputeKernel :=
  let vscatter_add_ptr : RegionName := "vscatter_add"
  let vgather_1_ptr : RegionName := "vgather_1"
  let vadd_1_ptr : RegionName := "vadd_1"
  triton {
    r24_z = tl.arange($(320))
    r24_value = (tl.load($(vscatter_add_ptr) + r24_z, dtype=tl.float32) + tl.load($(vgather_1_ptr) + r24_z, dtype=tl.float32))
    r24_value = r24_value.to(tl.float32)
    r24_value = tl.broadcast_to(r24_value, [$(320)])
    tl.store($(vadd_1_ptr) + r24_z, r24_value)
  }

def original25 : ComputeKernel :=
  let vneg_4_ptr : RegionName := "vneg_4"
  let vadd_2_ptr : RegionName := "vadd_2"
  triton {
    r25_z = tl.arange($(327680))
    r25_value = (tl.load($(vneg_4_ptr) + ((((r25_z / $(1024)) % $(320)) * $(1024)) + (r25_z % $(1024))), dtype=tl.float32) + 0.0)
    r25_value = r25_value.to(tl.float32)
    r25_value = tl.broadcast_to(r25_value, [$(327680)])
    tl.store($(vadd_2_ptr) + r25_z, r25_value)
  }

def original26 : ComputeKernel :=
  let parameter1_ptr : RegionName := "parameter1"
  let vadd_1_ptr : RegionName := "vadd_1"
  let vadd_2_ptr : RegionName := "vadd_2"
  let vscatter_ptr : RegionName := "vscatter"
  triton {
    r26_z = tl.arange($(327680))
    r26_value = tl.broadcast_to(tl.load($(vadd_2_ptr) + ((((r26_z / $(1024)) % $(320)) * $(1024)) + (r26_z % $(1024))), dtype=tl.float32), [$(327680)])
    for r26_lane in range($(1)) {
      r26_value = tl.where(tl.load($(parameter1_ptr) + ((((r26_z / $(1024)) % $(320)) + r26_lane) % $(320)), dtype=tl.int64) == tl.cast((r26_z % $(1024)), tl.int64), tl.load($(vadd_1_ptr) + ((r26_z / $(1024)) % $(320)), dtype=tl.float32), r26_value)
    }
    r26_value = r26_value.to(tl.float32)
    r26_value = tl.broadcast_to(r26_value, [$(327680)])
    tl.store($(vscatter_ptr) + r26_z, r26_value)
  }

def original27 : ComputeKernel :=
  let vmax_1_index_ptr : RegionName := "vmax_1_index"
  let vscatter_ptr : RegionName := "vscatter"
  let vgather_2_ptr : RegionName := "vgather_2"
  triton {
    r27_z = tl.arange($(320))
    r27_value = tl.load($(vscatter_ptr) + ((r27_z * $(1024)) + (tl.load($(vmax_1_index_ptr) + r27_z, dtype=tl.int64) % $(1024))), dtype=tl.float32)
    r27_value = r27_value.to(tl.float32)
    r27_value = tl.broadcast_to(r27_value, [$(320)])
    tl.store($(vgather_2_ptr) + r27_z, r27_value)
  }

def original28 : ComputeKernel :=
  let vadd_ptr : RegionName := "vadd"
  let vgather_2_ptr : RegionName := "vgather_2"
  let vadd_3_ptr : RegionName := "vadd_3"
  triton {
    r28_z = tl.arange($(320))
    r28_value = (tl.load($(vgather_2_ptr) + r28_z, dtype=tl.float32) + tl.load($(vadd_ptr) + r28_z, dtype=tl.float32))
    r28_value = r28_value.to(tl.float32)
    r28_value = tl.broadcast_to(r28_value, [$(320)])
    tl.store($(vadd_3_ptr) + r28_z, r28_value)
  }

def original29 : ComputeKernel :=
  let vscatter_ptr : RegionName := "vscatter"
  let vadd_4_ptr : RegionName := "vadd_4"
  triton {
    r29_z = tl.arange($(327680))
    r29_value = (tl.load($(vscatter_ptr) + ((((r29_z / $(1024)) % $(320)) * $(1024)) + (r29_z % $(1024))), dtype=tl.float32) + 0.0)
    r29_value = r29_value.to(tl.float32)
    r29_value = tl.broadcast_to(r29_value, [$(327680)])
    tl.store($(vadd_4_ptr) + r29_z, r29_value)
  }

def original30 : ComputeKernel :=
  let vmax_1_index_ptr : RegionName := "vmax_1_index"
  let vadd_3_ptr : RegionName := "vadd_3"
  let vadd_4_ptr : RegionName := "vadd_4"
  let vscatter_1_ptr : RegionName := "vscatter_1"
  triton {
    r30_z = tl.arange($(327680))
    r30_value = tl.broadcast_to(tl.load($(vadd_4_ptr) + ((((r30_z / $(1024)) % $(320)) * $(1024)) + (r30_z % $(1024))), dtype=tl.float32), [$(327680)])
    for r30_lane in range($(1)) {
      r30_value = tl.where(tl.load($(vmax_1_index_ptr) + ((r30_z / $(1024)) % $(320)), dtype=tl.int64) == tl.cast((r30_z % $(1024)), tl.int64), tl.load($(vadd_3_ptr) + ((r30_z / $(1024)) % $(320)), dtype=tl.float32), r30_value)
    }
    r30_value = r30_value.to(tl.float32)
    r30_value = tl.broadcast_to(r30_value, [$(327680)])
    tl.store($(vscatter_1_ptr) + r30_z, r30_value)
  }

def original31 : ComputeKernel :=
  let vscatter_1_ptr : RegionName := "vscatter_1"
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  triton {
    r31_z = tl.arange($(327680))
    r31_value = tl.load($(vscatter_1_ptr) + ((((r31_z / $(1024)) % $(320)) * $(1024)) + (r31_z % $(1024))), dtype=tl.float32)
    r31_value = r31_value.to(tl.bfloat16)
    r31_value = tl.broadcast_to(r31_value, [$(327680)])
    tl.store($(vto_copy_3_ptr) + r31_z, r31_value)
  }

def original32 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_3_ptr : RegionName := "vto_copy_3"
  let vmm_1_ptr : RegionName := "vmm_1"
  triton {
    r32_row = tl.arange($(1024))
    r32_col = tl.arange($(64))
    r32_lane = tl.arange($(320))
    r32_left = tl.load($(vto_copy_3_ptr) + (((r32_lane[None, :] % $(320)) * $(1024)) + (r32_row[:, None] % $(1024))), dtype=tl.bfloat16)
    r32_right = tl.load($(input0_ptr) + (((r32_lane[:, None] % $(320)) * $(64)) + (r32_col[None, :] % $(64))), dtype=tl.bfloat16)
    r32_value = tl.dot(r32_left, r32_right)
    r32_value = r32_value.to(tl.bfloat16)
    tl.store($(vmm_1_ptr) + ((r32_row[:, None] * $(64)) + r32_col[None, :]), r32_value)
  }

def original33 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vmm_1_ptr : RegionName := "vmm_1"
  triton {
    z = tl.arange($(65536))
    value = tl.load($(vmm_1_ptr) + ((((z / $(64)) % $(1024)) * $(64)) + (z % $(64))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(65536)])
    tl.store($(out_ptr) + z, value)
  }

theorem original_source : VeriTile.Bench.PretrainKernels.local_chunked_lm_loss_wgrad.Kernels.original.surfaceBody =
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
    original33.surfaceBody := rfl

#axiomsClean original_source
end
end VeriTile.Triton.FP.ChunkedLM.WGrad
