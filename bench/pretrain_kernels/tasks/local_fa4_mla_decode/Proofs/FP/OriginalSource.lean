import bench.pretrain_kernels.tasks.local_fa4_mla_decode.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.FA4MLA.Decode
open VeriTile Triton
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 16000000

def original0 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let input2_ptr : RegionName := "input2"
  let vcat_ptr : RegionName := "vcat"
  triton {
    r0_z = tl.arange($(18432))
    r0_value = tl.where((r0_z % $(576)) < $(64), tl.load($(input0_ptr) + ((((r0_z / $(4608)) % $(4)) * $(512)) + (((r0_z / $(576)) % $(8)) * $(64)) + (((r0_z % $(576)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.load($(input2_ptr) + ((((r0_z / $(4608)) % $(4)) * $(4096)) + (((r0_z / $(576)) % $(8)) * $(512)) + (((r0_z % $(576)) - $(64)) % $(512))), dtype=tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(18432)])
    tl.store($(vcat_ptr) + r0_z, r0_value)
  }

def original1 : ComputeKernel :=
  let input1_ptr : RegionName := "input1"
  let input3_ptr : RegionName := "input3"
  let vcat_1_ptr : RegionName := "vcat_1"
  triton {
    r1_z = tl.arange($(589824))
    r1_value = tl.where((r1_z % $(576)) < $(64), tl.load($(input1_ptr) + ((((r1_z / $(147456)) % $(4)) * $(16384)) + (((r1_z / $(576)) % $(256)) * $(64)) + (((r1_z % $(576)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.load($(input3_ptr) + ((((r1_z / $(147456)) % $(4)) * $(131072)) + (((r1_z / $(576)) % $(256)) * $(512)) + (((r1_z % $(576)) - $(64)) % $(512))), dtype=tl.bfloat16))
    r1_value = r1_value.to(tl.bfloat16)
    r1_value = tl.broadcast_to(r1_value, [$(589824)])
    tl.store($(vcat_1_ptr) + r1_z, r1_value)
  }

def original2 : ComputeKernel :=
  let vcat_ptr : RegionName := "vcat"
  let vcat_1_ptr : RegionName := "vcat_1"
  let vbmm_ptr : RegionName := "vbmm"
  triton {
    r2_row = tl.arange($(1))
    r2_col = tl.arange($(256))
    r2_lane = tl.arange($(576))
    for r2_group in range($(32)) {
      r2_left = tl.load($(vcat_ptr) + (((((((r2_group % $(32)) * $(576)) + (r2_row[:, None] * $(576)) + r2_lane[None, :]) / $(4608)) % $(4)) * $(4608)) + ((((((r2_group % $(32)) * $(576)) + (r2_row[:, None] * $(576)) + r2_lane[None, :]) / $(576)) % $(8)) * $(576)) + ((((r2_group % $(32)) * $(576)) + (r2_row[:, None] * $(576)) + r2_lane[None, :]) % $(576))), dtype=tl.bfloat16)
      r2_right = tl.load($(vcat_1_ptr) + (((((((r2_group % $(32)) * $(147456)) + (r2_lane[:, None] * $(256)) + r2_col[None, :]) / $(1179648)) % $(4)) * $(147456)) + (((((r2_group % $(32)) * $(147456)) + (r2_lane[:, None] * $(256)) + r2_col[None, :]) % $(256)) * $(576)) + (((((r2_group % $(32)) * $(147456)) + (r2_lane[:, None] * $(256)) + r2_col[None, :]) / $(256)) % $(576))), dtype=tl.bfloat16)
      r2_value = tl.dot(r2_left, r2_right)
      r2_value = r2_value.to(tl.bfloat16)
      tl.store($(vbmm_ptr) + ((r2_group * $(256)) + (r2_row[:, None] * $(256)) + r2_col[None, :]), r2_value)
    }
  }

def original3 : ComputeKernel :=
  let vbmm_ptr : RegionName := "vbmm"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r3_z = tl.arange($(8192))
    r3_value = (tl.load($(vbmm_ptr) + ((((r3_z / $(2048)) % $(4)) * $(2048)) + (((r3_z / $(256)) % $(8)) * $(256)) + (r3_z % $(256))), dtype=tl.bfloat16) * tl.cast(0.041666666666666664, tl.bfloat16))
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(8192)])
    tl.store($(vmul_ptr) + r3_z, r3_value)
  }

def original4 : ComputeKernel :=
  let vmul_ptr : RegionName := "vmul"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r4_z = tl.arange($(8192))
    r4_value = tl.load($(vmul_ptr) + ((((r4_z / $(2048)) % $(4)) * $(2048)) + (((r4_z / $(256)) % $(8)) * $(256)) + (r4_z % $(256))), dtype=tl.bfloat16)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(8192)])
    tl.store($(vto_copy_ptr) + r4_z, r4_value)
  }

def original5 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vsoftmax_ptr : RegionName := "vsoftmax"
  triton {
    r5_z = tl.arange($(8192))
    r5_lane = tl.arange($(256))
    r5_row_values = tl.load($(vto_copy_ptr) + ((((r5_z[:, None] / $(2048)) % $(4)) * $(2048)) + (((r5_z[:, None] / $(256)) % $(8)) * $(256)) + (r5_lane[None, :] % $(256))), dtype=tl.float32)
    r5_maximum = tl.max(r5_row_values, axis=1, keep_dims=true)
    r5_weights = tl.exp(r5_row_values - r5_maximum)
    r5_total = tl.sum(r5_weights, axis=1)
    r5_maximum = tl.max(r5_row_values, axis=1)
    r5_value = tl.exp(tl.load($(vto_copy_ptr) + ((((r5_z / $(2048)) % $(4)) * $(2048)) + (((r5_z / $(256)) % $(8)) * $(256)) + (r5_z % $(256))), dtype=tl.float32) - r5_maximum) / r5_total
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(8192)])
    tl.store($(vsoftmax_ptr) + r5_z, r5_value)
  }

def original6 : ComputeKernel :=
  let vsoftmax_ptr : RegionName := "vsoftmax"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r6_z = tl.arange($(8192))
    r6_value = tl.load($(vsoftmax_ptr) + ((((r6_z / $(2048)) % $(4)) * $(2048)) + (((r6_z / $(256)) % $(8)) * $(256)) + (r6_z % $(256))), dtype=tl.float32)
    r6_value = r6_value.to(tl.bfloat16)
    r6_value = tl.broadcast_to(r6_value, [$(8192)])
    tl.store($(vto_copy_1_ptr) + r6_z, r6_value)
  }

def original7 : ComputeKernel :=
  let input3_ptr : RegionName := "input3"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vbmm_1_ptr : RegionName := "vbmm_1"
  triton {
    r7_row = tl.arange($(1))
    r7_col = tl.arange($(512))
    r7_lane = tl.arange($(256))
    for r7_group in range($(32)) {
      r7_left = tl.load($(vto_copy_1_ptr) + (((((((r7_group % $(32)) * $(256)) + (r7_row[:, None] * $(256)) + r7_lane[None, :]) / $(2048)) % $(4)) * $(2048)) + ((((((r7_group % $(32)) * $(256)) + (r7_row[:, None] * $(256)) + r7_lane[None, :]) / $(256)) % $(8)) * $(256)) + ((((r7_group % $(32)) * $(256)) + (r7_row[:, None] * $(256)) + r7_lane[None, :]) % $(256))), dtype=tl.bfloat16)
      r7_right = tl.load($(input3_ptr) + (((((((r7_group % $(32)) * $(131072)) + (r7_lane[:, None] * $(512)) + r7_col[None, :]) / $(1048576)) % $(4)) * $(131072)) + ((((((r7_group % $(32)) * $(131072)) + (r7_lane[:, None] * $(512)) + r7_col[None, :]) / $(512)) % $(256)) * $(512)) + ((((r7_group % $(32)) * $(131072)) + (r7_lane[:, None] * $(512)) + r7_col[None, :]) % $(512))), dtype=tl.bfloat16)
      r7_value = tl.dot(r7_left, r7_right)
      r7_value = r7_value.to(tl.bfloat16)
      tl.store($(vbmm_1_ptr) + ((r7_group * $(512)) + (r7_row[:, None] * $(512)) + r7_col[None, :]), r7_value)
    }
  }

def original8 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vbmm_1_ptr : RegionName := "vbmm_1"
  triton {
    z = tl.arange($(16384))
    value = tl.load($(vbmm_1_ptr) + ((((z / $(4096)) % $(4)) * $(4096)) + (((z / $(512)) % $(8)) * $(512)) + (z % $(512))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(16384)])
    tl.store($(out_ptr) + z, value)
  }

theorem original_source : VeriTile.Bench.PretrainKernels.local_fa4_mla_decode.Kernels.original.surfaceBody =
    original0.surfaceBody ++
    original1.surfaceBody ++
    original2.surfaceBody ++
    original3.surfaceBody ++
    original4.surfaceBody ++
    original5.surfaceBody ++
    original6.surfaceBody ++
    original7.surfaceBody ++
    original8.surfaceBody := rfl

#axiomsClean original_source
end
end VeriTile.Triton.FP.FA4MLA.Decode
