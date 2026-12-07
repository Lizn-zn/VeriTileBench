import bench.pretrain_kernels.tasks.local_fa4_mla_prefill.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.FA4MLA.Prefill
open VeriTile Triton
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 16000000

def original0 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let input2_ptr : RegionName := "input2"
  let vcat_ptr : RegionName := "vcat"
  triton {
    r0_z = tl.arange($(1179648))
    r0_value = tl.where((r0_z % $(576)) < $(64), tl.load($(input0_ptr) + ((((r0_z / $(589824)) % $(2)) * $(65536)) + (((r0_z / $(4608)) % $(128)) * $(512)) + (((r0_z / $(576)) % $(8)) * $(64)) + (((r0_z % $(576)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.load($(input2_ptr) + ((((r0_z / $(589824)) % $(2)) * $(524288)) + (((r0_z / $(4608)) % $(128)) * $(4096)) + (((r0_z / $(576)) % $(8)) * $(512)) + (((r0_z % $(576)) - $(64)) % $(512))), dtype=tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(1179648)])
    tl.store($(vcat_ptr) + r0_z, r0_value)
  }

def original1 : ComputeKernel :=
  let input1_ptr : RegionName := "input1"
  let input3_ptr : RegionName := "input3"
  let vcat_1_ptr : RegionName := "vcat_1"
  triton {
    r1_z = tl.arange($(147456))
    r1_value = tl.where((r1_z % $(576)) < $(64), tl.load($(input1_ptr) + ((((r1_z / $(73728)) % $(2)) * $(8192)) + (((r1_z / $(576)) % $(128)) * $(64)) + (((r1_z % $(576)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.load($(input3_ptr) + ((((r1_z / $(73728)) % $(2)) * $(65536)) + (((r1_z / $(576)) % $(128)) * $(512)) + (((r1_z % $(576)) - $(64)) % $(512))), dtype=tl.bfloat16))
    r1_value = r1_value.to(tl.bfloat16)
    r1_value = tl.broadcast_to(r1_value, [$(147456)])
    tl.store($(vcat_1_ptr) + r1_z, r1_value)
  }

def original2 : ComputeKernel :=
  let vtriu_ptr : RegionName := "vtriu"
  triton {
    r2_z = tl.arange($(16384))
    r2_value = tl.where((r2_z % $(128)) >= ((r2_z / $(128)) % $(128)) + $(1), true, false)
    r2_value = tl.broadcast_to(r2_value, [$(16384)])
    tl.store($(vtriu_ptr) + r2_z, r2_value)
  }

def original3 : ComputeKernel :=
  let vtriu_ptr : RegionName := "vtriu"
  let vmasked_fill_ptr : RegionName := "vmasked_fill"
  triton {
    r3_z = tl.arange($(32768))
    r3_value = tl.where(tl.load($(vtriu_ptr) + ((((r3_z / $(128)) % $(128)) * $(128)) + (r3_z % $(128))), dtype=tl.int1), tl.cast(-338953138925153547590470800371487866880.0, tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(32768)])
    tl.store($(vmasked_fill_ptr) + r3_z, r3_value)
  }

def original4 : ComputeKernel :=
  let vcat_ptr : RegionName := "vcat"
  let vcat_1_ptr : RegionName := "vcat_1"
  let vbmm_ptr : RegionName := "vbmm"
  triton {
    r4_row = tl.arange($(128))
    r4_col = tl.arange($(128))
    r4_lane = tl.arange($(576))
    for r4_group in range($(16)) {
      r4_left = tl.load($(vcat_ptr) + (((((((r4_group % $(16)) * $(73728)) + (r4_row[:, None] * $(576)) + r4_lane[None, :]) / $(589824)) % $(2)) * $(589824)) + ((((((r4_group % $(16)) * $(73728)) + (r4_row[:, None] * $(576)) + r4_lane[None, :]) / $(576)) % $(128)) * $(4608)) + ((((((r4_group % $(16)) * $(73728)) + (r4_row[:, None] * $(576)) + r4_lane[None, :]) / $(73728)) % $(8)) * $(576)) + ((((r4_group % $(16)) * $(73728)) + (r4_row[:, None] * $(576)) + r4_lane[None, :]) % $(576))), dtype=tl.bfloat16)
      r4_right = tl.load($(vcat_1_ptr) + (((((((r4_group % $(16)) * $(73728)) + (r4_lane[:, None] * $(128)) + r4_col[None, :]) / $(589824)) % $(2)) * $(73728)) + (((((r4_group % $(16)) * $(73728)) + (r4_lane[:, None] * $(128)) + r4_col[None, :]) % $(128)) * $(576)) + (((((r4_group % $(16)) * $(73728)) + (r4_lane[:, None] * $(128)) + r4_col[None, :]) / $(128)) % $(576))), dtype=tl.bfloat16)
      r4_value = tl.dot(r4_left, r4_right)
      r4_value = r4_value.to(tl.bfloat16)
      tl.store($(vbmm_ptr) + ((r4_group * $(16384)) + (r4_row[:, None] * $(128)) + r4_col[None, :]), r4_value)
    }
  }

def original5 : ComputeKernel :=
  let vbmm_ptr : RegionName := "vbmm"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r5_z = tl.arange($(262144))
    r5_value = (tl.load($(vbmm_ptr) + ((((r5_z / $(131072)) % $(2)) * $(131072)) + (((r5_z / $(16384)) % $(8)) * $(16384)) + (((r5_z / $(128)) % $(128)) * $(128)) + (r5_z % $(128))), dtype=tl.bfloat16) * tl.cast(0.041666666666666664, tl.bfloat16))
    r5_value = r5_value.to(tl.bfloat16)
    r5_value = tl.broadcast_to(r5_value, [$(262144)])
    tl.store($(vmul_ptr) + r5_z, r5_value)
  }

def original6 : ComputeKernel :=
  let vmasked_fill_ptr : RegionName := "vmasked_fill"
  let vmul_ptr : RegionName := "vmul"
  let vadd_ptr : RegionName := "vadd"
  triton {
    r6_z = tl.arange($(262144))
    r6_value = (tl.load($(vmul_ptr) + ((((r6_z / $(131072)) % $(2)) * $(131072)) + (((r6_z / $(16384)) % $(8)) * $(16384)) + (((r6_z / $(128)) % $(128)) * $(128)) + (r6_z % $(128))), dtype=tl.bfloat16) + tl.load($(vmasked_fill_ptr) + ((((r6_z / $(131072)) % $(2)) * $(16384)) + (((r6_z / $(128)) % $(128)) * $(128)) + (r6_z % $(128))), dtype=tl.bfloat16))
    r6_value = r6_value.to(tl.bfloat16)
    r6_value = tl.broadcast_to(r6_value, [$(262144)])
    tl.store($(vadd_ptr) + r6_z, r6_value)
  }

def original7 : ComputeKernel :=
  let vadd_ptr : RegionName := "vadd"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r7_z = tl.arange($(262144))
    r7_value = tl.load($(vadd_ptr) + ((((r7_z / $(131072)) % $(2)) * $(131072)) + (((r7_z / $(16384)) % $(8)) * $(16384)) + (((r7_z / $(128)) % $(128)) * $(128)) + (r7_z % $(128))), dtype=tl.bfloat16)
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(262144)])
    tl.store($(vto_copy_ptr) + r7_z, r7_value)
  }

def original8 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vsoftmax_ptr : RegionName := "vsoftmax"
  triton {
    r8_z = tl.arange($(262144))
    r8_lane = tl.arange($(128))
    r8_row_values = tl.load($(vto_copy_ptr) + ((((r8_z[:, None] / $(131072)) % $(2)) * $(131072)) + (((r8_z[:, None] / $(16384)) % $(8)) * $(16384)) + (((r8_z[:, None] / $(128)) % $(128)) * $(128)) + (r8_lane[None, :] % $(128))), dtype=tl.float32)
    r8_maximum = tl.max(r8_row_values, axis=1, keep_dims=true)
    r8_weights = tl.exp(r8_row_values - r8_maximum)
    r8_total = tl.sum(r8_weights, axis=1)
    r8_maximum = tl.max(r8_row_values, axis=1)
    r8_value = tl.exp(tl.load($(vto_copy_ptr) + ((((r8_z / $(131072)) % $(2)) * $(131072)) + (((r8_z / $(16384)) % $(8)) * $(16384)) + (((r8_z / $(128)) % $(128)) * $(128)) + (r8_z % $(128))), dtype=tl.float32) - r8_maximum) / r8_total
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(262144)])
    tl.store($(vsoftmax_ptr) + r8_z, r8_value)
  }

def original9 : ComputeKernel :=
  let vsoftmax_ptr : RegionName := "vsoftmax"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r9_z = tl.arange($(262144))
    r9_value = tl.load($(vsoftmax_ptr) + ((((r9_z / $(131072)) % $(2)) * $(131072)) + (((r9_z / $(16384)) % $(8)) * $(16384)) + (((r9_z / $(128)) % $(128)) * $(128)) + (r9_z % $(128))), dtype=tl.float32)
    r9_value = r9_value.to(tl.bfloat16)
    r9_value = tl.broadcast_to(r9_value, [$(262144)])
    tl.store($(vto_copy_1_ptr) + r9_z, r9_value)
  }

def original10 : ComputeKernel :=
  let input3_ptr : RegionName := "input3"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let vbmm_1_ptr : RegionName := "vbmm_1"
  triton {
    r10_row = tl.arange($(128))
    r10_col = tl.arange($(512))
    r10_lane = tl.arange($(128))
    for r10_group in range($(16)) {
      r10_left = tl.load($(vto_copy_1_ptr) + (((((((r10_group % $(16)) * $(16384)) + (r10_row[:, None] * $(128)) + r10_lane[None, :]) / $(131072)) % $(2)) * $(131072)) + ((((((r10_group % $(16)) * $(16384)) + (r10_row[:, None] * $(128)) + r10_lane[None, :]) / $(16384)) % $(8)) * $(16384)) + ((((((r10_group % $(16)) * $(16384)) + (r10_row[:, None] * $(128)) + r10_lane[None, :]) / $(128)) % $(128)) * $(128)) + ((((r10_group % $(16)) * $(16384)) + (r10_row[:, None] * $(128)) + r10_lane[None, :]) % $(128))), dtype=tl.bfloat16)
      r10_right = tl.load($(input3_ptr) + (((((((r10_group % $(16)) * $(65536)) + (r10_lane[:, None] * $(512)) + r10_col[None, :]) / $(524288)) % $(2)) * $(65536)) + ((((((r10_group % $(16)) * $(65536)) + (r10_lane[:, None] * $(512)) + r10_col[None, :]) / $(512)) % $(128)) * $(512)) + ((((r10_group % $(16)) * $(65536)) + (r10_lane[:, None] * $(512)) + r10_col[None, :]) % $(512))), dtype=tl.bfloat16)
      r10_value = tl.dot(r10_left, r10_right)
      r10_value = r10_value.to(tl.bfloat16)
      tl.store($(vbmm_1_ptr) + ((r10_group * $(65536)) + (r10_row[:, None] * $(512)) + r10_col[None, :]), r10_value)
    }
  }

def original11 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vbmm_1_ptr : RegionName := "vbmm_1"
  triton {
    z = tl.arange($(1048576))
    value = tl.load($(vbmm_1_ptr) + ((((z / $(524288)) % $(2)) * $(524288)) + (((z / $(512)) % $(8)) * $(65536)) + (((z / $(4096)) % $(128)) * $(512)) + (z % $(512))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(1048576)])
    tl.store($(out_ptr) + z, value)
  }

theorem original_source : VeriTile.Bench.PretrainKernels.local_fa4_mla_prefill.Kernels.original.surfaceBody =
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
    original11.surfaceBody := rfl

#axiomsClean original_source
end
end VeriTile.Triton.FP.FA4MLA.Prefill
