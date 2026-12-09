import bench.pretrain_kernels.tasks.local_chunked_lm_loss_fwd.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.ChunkedLM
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
  let vsum_1_ptr : RegionName := "vsum_1"
  let vlog_ptr : RegionName := "vlog"
  triton {
    r10_z = tl.arange($(320))
    r10_value = tl.log(tl.load($(vsum_1_ptr) + r10_z, dtype=tl.float32))
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(320)])
    tl.store($(vlog_ptr) + r10_z, r10_value)
  }

def original11 : ComputeKernel :=
  let parameter1_ptr : RegionName := "parameter1"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vgather_ptr : RegionName := "vgather"
  triton {
    r11_z = tl.arange($(320))
    r11_value = tl.load($(vto_copy_1_ptr) + ((r11_z * $(1024)) + (tl.load($(parameter1_ptr) + r11_z, dtype=tl.int64) % $(1024))), dtype=tl.float32)
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(320)])
    tl.store($(vgather_ptr) + r11_z, r11_value)
  }

def original12 : ComputeKernel :=
  let vmax_1_value_ptr : RegionName := "vmax_1_value"
  let vgather_ptr : RegionName := "vgather"
  let vsub_1_ptr : RegionName := "vsub_1"
  triton {
    r12_z = tl.arange($(320))
    r12_value = (tl.load($(vgather_ptr) + r12_z, dtype=tl.float32) - tl.load($(vmax_1_value_ptr) + r12_z, dtype=tl.float32))
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(320)])
    tl.store($(vsub_1_ptr) + r12_z, r12_value)
  }

def original13 : ComputeKernel :=
  let vlog_ptr : RegionName := "vlog"
  let vsub_1_ptr : RegionName := "vsub_1"
  let vsub_2_ptr : RegionName := "vsub_2"
  triton {
    r13_z = tl.arange($(320))
    r13_value = (tl.load($(vsub_1_ptr) + r13_z, dtype=tl.float32) - tl.load($(vlog_ptr) + r13_z, dtype=tl.float32))
    r13_value = r13_value.to(tl.float32)
    r13_value = tl.broadcast_to(r13_value, [$(320)])
    tl.store($(vsub_2_ptr) + r13_z, r13_value)
  }

def original14 : ComputeKernel :=
  let vsub_2_ptr : RegionName := "vsub_2"
  let vneg_ptr : RegionName := "vneg"
  triton {
    r14_z = tl.arange($(320))
    r14_value = -tl.load($(vsub_2_ptr) + r14_z, dtype=tl.float32)
    r14_value = r14_value.to(tl.float32)
    r14_value = tl.broadcast_to(r14_value, [$(320)])
    tl.store($(vneg_ptr) + r14_z, r14_value)
  }

def original15 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vneg_ptr : RegionName := "vneg"
  let vmul_1_ptr : RegionName := "vmul_1"
  triton {
    r15_z = tl.arange($(320))
    r15_value = (tl.load($(vneg_ptr) + r15_z, dtype=tl.float32) * tl.load($(vto_copy_ptr) + r15_z, dtype=tl.float32))
    r15_value = r15_value.to(tl.float32)
    r15_value = tl.broadcast_to(r15_value, [$(320)])
    tl.store($(vmul_1_ptr) + r15_z, r15_value)
  }

def original16 : ComputeKernel :=
  let vmul_1_ptr : RegionName := "vmul_1"
  let vsum_2_ptr : RegionName := "vsum_2"
  triton {
    r16_z = tl.arange($(1))
    r16_lane = tl.arange($(320))
    r16_value = tl.sum(tl.load($(vmul_1_ptr) + r16_lane[None, :], dtype=tl.float32), axis=1)
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(1)])
    tl.store($(vsum_2_ptr) + r16_z, r16_value)
  }

def original17 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vsum_2_ptr : RegionName := "vsum_2"
  triton {
    z = tl.arange($(1))
    value = tl.load($(vsum_2_ptr) + $(0), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(1)])
    tl.store($(out_ptr) + z, value)
  }

theorem original_source : VeriTile.Bench.PretrainKernels.local_chunked_lm_loss_fwd.Kernels.original.surfaceBody =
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
    original17.surfaceBody := rfl

#axiomsClean original_source
end
end VeriTile.Triton.FP.ChunkedLM
