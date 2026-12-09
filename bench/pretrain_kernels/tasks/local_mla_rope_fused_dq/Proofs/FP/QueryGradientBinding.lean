import VeriTile.Meta.StatementAudit
import bench.pretrain_kernels.tasks.local_mla_rope_fused_dq.Proofs.FP.PrefixSource
import bench.pretrain_kernels.tasks.local_mla_rope_fused_dq.Kernels
namespace VeriTile.Triton.FP.MLARotary.QueryGradient
open VeriTile Triton
open VeriTile.Triton.FP.MLARotary.Prefix
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000

def original14 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_6_ptr : RegionName := "vto_copy_6"
  let vmul_15_ptr : RegionName := "vmul_15"
  triton {
    r14_z = tl.arange($(12288))
    r14_value = (tl.load($(input0_ptr) + ((((r14_z / $(6144)) % $(2)) * $(98304)) + (((r14_z / $(512)) % $(12)) * $(8192)) + (((r14_z / $(4)) % $(128)) * $(64)) + (r14_z % $(4)) + $(20)), dtype=tl.bfloat16) * tl.load($(vto_copy_6_ptr) + ((((r14_z / $(4)) % $(128)) * $(8)) + (r14_z % $(4))), dtype=tl.bfloat16))
    r14_value = r14_value.to(tl.bfloat16)
    r14_value = tl.broadcast_to(r14_value, [$(12288)])
    tl.store($(vmul_15_ptr) + r14_z, r14_value)
  }

def original15 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  let vmul_16_ptr : RegionName := "vmul_16"
  triton {
    r15_z = tl.arange($(12288))
    r15_value = (tl.load($(input0_ptr) + ((((r15_z / $(6144)) % $(2)) * $(98304)) + (((r15_z / $(512)) % $(12)) * $(8192)) + (((r15_z / $(4)) % $(128)) * $(64)) + (r15_z % $(4)) + $(20)), dtype=tl.bfloat16) * tl.load($(vto_copy_5_ptr) + ((((r15_z / $(4)) % $(128)) * $(8)) + (r15_z % $(4))), dtype=tl.bfloat16))
    r15_value = r15_value.to(tl.bfloat16)
    r15_value = tl.broadcast_to(r15_value, [$(12288)])
    tl.store($(vmul_16_ptr) + r15_z, r15_value)
  }

def original16 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vneg_ptr : RegionName := "vneg"
  triton {
    r16_z = tl.arange($(12288))
    r16_value = -tl.load($(input0_ptr) + ((((r16_z / $(6144)) % $(2)) * $(98304)) + (((r16_z / $(512)) % $(12)) * $(8192)) + (((r16_z / $(4)) % $(128)) * $(64)) + (r16_z % $(4)) + $(16)), dtype=tl.bfloat16)
    r16_value = r16_value.to(tl.bfloat16)
    r16_value = tl.broadcast_to(r16_value, [$(12288)])
    tl.store($(vneg_ptr) + r16_z, r16_value)
  }

def original17 : ComputeKernel :=
  let vto_copy_6_ptr : RegionName := "vto_copy_6"
  let vneg_ptr : RegionName := "vneg"
  let vmul_17_ptr : RegionName := "vmul_17"
  triton {
    r17_z = tl.arange($(12288))
    r17_value = (tl.load($(vneg_ptr) + ((((r17_z / $(6144)) % $(2)) * $(6144)) + (((r17_z / $(512)) % $(12)) * $(512)) + (((r17_z / $(4)) % $(128)) * $(4)) + (r17_z % $(4))), dtype=tl.bfloat16) * tl.load($(vto_copy_6_ptr) + ((((r17_z / $(4)) % $(128)) * $(8)) + (r17_z % $(4))), dtype=tl.bfloat16))
    r17_value = r17_value.to(tl.bfloat16)
    r17_value = tl.broadcast_to(r17_value, [$(12288)])
    tl.store($(vmul_17_ptr) + r17_z, r17_value)
  }

def original18 : ComputeKernel :=
  let vmul_16_ptr : RegionName := "vmul_16"
  let vmul_17_ptr : RegionName := "vmul_17"
  let vadd_2_ptr : RegionName := "vadd_2"
  triton {
    r18_z = tl.arange($(12288))
    r18_value = (tl.load($(vmul_16_ptr) + ((((r18_z / $(6144)) % $(2)) * $(6144)) + (((r18_z / $(512)) % $(12)) * $(512)) + (((r18_z / $(4)) % $(128)) * $(4)) + (r18_z % $(4))), dtype=tl.bfloat16) + tl.load($(vmul_17_ptr) + ((((r18_z / $(6144)) % $(2)) * $(6144)) + (((r18_z / $(512)) % $(12)) * $(512)) + (((r18_z / $(4)) % $(128)) * $(4)) + (r18_z % $(4))), dtype=tl.bfloat16))
    r18_value = r18_value.to(tl.bfloat16)
    r18_value = tl.broadcast_to(r18_value, [$(12288)])
    tl.store($(vadd_2_ptr) + r18_z, r18_value)
  }

def original19 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  let vmul_18_ptr : RegionName := "vmul_18"
  triton {
    r19_z = tl.arange($(12288))
    r19_value = (tl.load($(input0_ptr) + ((((r19_z / $(6144)) % $(2)) * $(98304)) + (((r19_z / $(512)) % $(12)) * $(8192)) + (((r19_z / $(4)) % $(128)) * $(64)) + (r19_z % $(4)) + $(16)), dtype=tl.bfloat16) * tl.load($(vto_copy_5_ptr) + ((((r19_z / $(4)) % $(128)) * $(8)) + (r19_z % $(4))), dtype=tl.bfloat16))
    r19_value = r19_value.to(tl.bfloat16)
    r19_value = tl.broadcast_to(r19_value, [$(12288)])
    tl.store($(vmul_18_ptr) + r19_z, r19_value)
  }

def original20 : ComputeKernel :=
  let vmul_15_ptr : RegionName := "vmul_15"
  let vmul_18_ptr : RegionName := "vmul_18"
  let vadd_3_ptr : RegionName := "vadd_3"
  triton {
    r20_z = tl.arange($(12288))
    r20_value = (tl.load($(vmul_15_ptr) + ((((r20_z / $(6144)) % $(2)) * $(6144)) + (((r20_z / $(512)) % $(12)) * $(512)) + (((r20_z / $(4)) % $(128)) * $(4)) + (r20_z % $(4))), dtype=tl.bfloat16) + tl.load($(vmul_18_ptr) + ((((r20_z / $(6144)) % $(2)) * $(6144)) + (((r20_z / $(512)) % $(12)) * $(512)) + (((r20_z / $(4)) % $(128)) * $(4)) + (r20_z % $(4))), dtype=tl.bfloat16))
    r20_value = r20_value.to(tl.bfloat16)
    r20_value = tl.broadcast_to(r20_value, [$(12288)])
    tl.store($(vadd_3_ptr) + r20_z, r20_value)
  }

def original21 : ComputeKernel :=
  let vadd_2_ptr : RegionName := "vadd_2"
  let vslice_backward_ptr : RegionName := "vslice_backward"
  triton {
    r21_z = tl.arange($(24576))
    r21_value = tl.where((((r21_z % $(8)) >= $(1)) & ((r21_z % $(8)) < $(8)) & (((r21_z % $(8)) - $(1)) % $(2) == $(0))), tl.load($(vadd_2_ptr) + ((((r21_z / $(12288)) % $(2)) * $(6144)) + (((r21_z / $(1024)) % $(12)) * $(512)) + (((r21_z / $(8)) % $(128)) * $(4)) + ((((r21_z % $(8)) - $(1)) / $(2)) % $(4))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r21_value = r21_value.to(tl.bfloat16)
    r21_value = tl.broadcast_to(r21_value, [$(24576)])
    tl.store($(vslice_backward_ptr) + r21_z, r21_value)
  }

def original22 : ComputeKernel :=
  let vadd_3_ptr : RegionName := "vadd_3"
  let vslice_backward_1_ptr : RegionName := "vslice_backward_1"
  triton {
    r22_z = tl.arange($(24576))
    r22_value = tl.where((((r22_z % $(8)) >= $(0)) & ((r22_z % $(8)) < $(8)) & (((r22_z % $(8)) - $(0)) % $(2) == $(0))), tl.load($(vadd_3_ptr) + ((((r22_z / $(12288)) % $(2)) * $(6144)) + (((r22_z / $(1024)) % $(12)) * $(512)) + (((r22_z / $(8)) % $(128)) * $(4)) + ((((r22_z % $(8)) - $(0)) / $(2)) % $(4))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r22_value = r22_value.to(tl.bfloat16)
    r22_value = tl.broadcast_to(r22_value, [$(24576)])
    tl.store($(vslice_backward_1_ptr) + r22_z, r22_value)
  }

def original23 : ComputeKernel :=
  let vslice_backward_ptr : RegionName := "vslice_backward"
  let vslice_backward_1_ptr : RegionName := "vslice_backward_1"
  let vadd_4_ptr : RegionName := "vadd_4"
  triton {
    r23_z = tl.arange($(24576))
    r23_value = (tl.load($(vslice_backward_ptr) + ((((r23_z / $(12288)) % $(2)) * $(12288)) + (((r23_z / $(1024)) % $(12)) * $(1024)) + (((r23_z / $(8)) % $(128)) * $(8)) + (r23_z % $(8))), dtype=tl.bfloat16) + tl.load($(vslice_backward_1_ptr) + ((((r23_z / $(12288)) % $(2)) * $(12288)) + (((r23_z / $(1024)) % $(12)) * $(1024)) + (((r23_z / $(8)) % $(128)) * $(8)) + (r23_z % $(8))), dtype=tl.bfloat16))
    r23_value = r23_value.to(tl.bfloat16)
    r23_value = tl.broadcast_to(r23_value, [$(24576)])
    tl.store($(vadd_4_ptr) + r23_z, r23_value)
  }

def original24 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vadd_4_ptr : RegionName := "vadd_4"
  let vcat_8_ptr : RegionName := "vcat_8"
  triton {
    r24_z = tl.arange($(73728))
    r24_value = tl.where((r24_z % $(24)) < $(16), tl.load($(input0_ptr) + ((((r24_z / $(36864)) % $(2)) * $(98304)) + (((r24_z / $(3072)) % $(12)) * $(8192)) + (((r24_z / $(24)) % $(128)) * $(64)) + (((r24_z % $(24)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.load($(vadd_4_ptr) + ((((r24_z / $(36864)) % $(2)) * $(12288)) + (((r24_z / $(3072)) % $(12)) * $(1024)) + (((r24_z / $(24)) % $(128)) * $(8)) + (((r24_z % $(24)) - $(16)) % $(8))), dtype=tl.bfloat16))
    r24_value = r24_value.to(tl.bfloat16)
    r24_value = tl.broadcast_to(r24_value, [$(73728)])
    tl.store($(vcat_8_ptr) + r24_z, r24_value)
  }

def original25 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vcat_8_ptr : RegionName := "vcat_8"
  triton {
    z = tl.arange($(73728))
    value = tl.load($(vcat_8_ptr) + ((((z / $(36864)) % $(2)) * $(36864)) + (((z / $(3072)) % $(12)) * $(3072)) + (((z / $(24)) % $(128)) * $(24)) + (z % $(24))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(73728)])
    tl.store($(out_ptr) + z, value)
  }

theorem original_source : VeriTile.Bench.PretrainKernels.local_mla_rope_fused_dq.Kernels.original.surfaceBody =
  (prefixOriginal) ++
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
  original25.surfaceBody := rfl

#axiomsClean original_source

def candidate14 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  let candidate_vmul_13_ptr : RegionName := "candidate_vmul_13"
  triton {
    r14_z = tl.arange($(12288))
    r14_value = (tl.load($(input0_ptr) + ((((r14_z / $(48)) % $(2)) * $(98304)) + (((r14_z / $(4)) % $(12)) * $(8192)) + (((r14_z / $(96)) % $(128)) * $(64)) + (r14_z % $(4)) + $(20)), dtype=tl.bfloat16) * tl.load($(candidate_vto_copy_2_ptr) + ((((r14_z / $(96)) % $(128)) * $(8)) + (r14_z % $(4)) + $(4)), dtype=tl.bfloat16))
    r14_value = r14_value.to(tl.bfloat16)
    r14_value = tl.broadcast_to(r14_value, [$(12288)])
    tl.store($(candidate_vmul_13_ptr) + r14_z, r14_value)
  }

def candidate15 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let candidate_vmul_14_ptr : RegionName := "candidate_vmul_14"
  triton {
    r15_z = tl.arange($(12288))
    r15_value = (tl.load($(input0_ptr) + ((((r15_z / $(48)) % $(2)) * $(98304)) + (((r15_z / $(4)) % $(12)) * $(8192)) + (((r15_z / $(96)) % $(128)) * $(64)) + (r15_z % $(4)) + $(20)), dtype=tl.bfloat16) * tl.load($(candidate_vto_copy_1_ptr) + ((((r15_z / $(96)) % $(128)) * $(8)) + (r15_z % $(4)) + $(4)), dtype=tl.bfloat16))
    r15_value = r15_value.to(tl.bfloat16)
    r15_value = tl.broadcast_to(r15_value, [$(12288)])
    tl.store($(candidate_vmul_14_ptr) + r15_z, r15_value)
  }

def candidate16 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vneg_ptr : RegionName := "candidate_vneg"
  triton {
    r16_z = tl.arange($(12288))
    r16_value = -tl.load($(input0_ptr) + ((((r16_z / $(48)) % $(2)) * $(98304)) + (((r16_z / $(4)) % $(12)) * $(8192)) + (((r16_z / $(96)) % $(128)) * $(64)) + (r16_z % $(4)) + $(16)), dtype=tl.bfloat16)
    r16_value = r16_value.to(tl.bfloat16)
    r16_value = tl.broadcast_to(r16_value, [$(12288)])
    tl.store($(candidate_vneg_ptr) + r16_z, r16_value)
  }

def candidate17 : ComputeKernel :=
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  let candidate_vneg_ptr : RegionName := "candidate_vneg"
  let candidate_vmul_15_ptr : RegionName := "candidate_vmul_15"
  triton {
    r17_z = tl.arange($(12288))
    r17_value = (tl.load($(candidate_vneg_ptr) + ((((r17_z / $(96)) % $(128)) * $(96)) + (((r17_z / $(48)) % $(2)) * $(48)) + (((r17_z / $(4)) % $(12)) * $(4)) + (r17_z % $(4))), dtype=tl.bfloat16) * tl.load($(candidate_vto_copy_2_ptr) + ((((r17_z / $(96)) % $(128)) * $(8)) + (r17_z % $(4))), dtype=tl.bfloat16))
    r17_value = r17_value.to(tl.bfloat16)
    r17_value = tl.broadcast_to(r17_value, [$(12288)])
    tl.store($(candidate_vmul_15_ptr) + r17_z, r17_value)
  }

def candidate18 : ComputeKernel :=
  let candidate_vmul_14_ptr : RegionName := "candidate_vmul_14"
  let candidate_vmul_15_ptr : RegionName := "candidate_vmul_15"
  let candidate_vadd_2_ptr : RegionName := "candidate_vadd_2"
  triton {
    r18_z = tl.arange($(12288))
    r18_value = (tl.load($(candidate_vmul_14_ptr) + ((((r18_z / $(96)) % $(128)) * $(96)) + (((r18_z / $(48)) % $(2)) * $(48)) + (((r18_z / $(4)) % $(12)) * $(4)) + (r18_z % $(4))), dtype=tl.bfloat16) + tl.load($(candidate_vmul_15_ptr) + ((((r18_z / $(96)) % $(128)) * $(96)) + (((r18_z / $(48)) % $(2)) * $(48)) + (((r18_z / $(4)) % $(12)) * $(4)) + (r18_z % $(4))), dtype=tl.bfloat16))
    r18_value = r18_value.to(tl.bfloat16)
    r18_value = tl.broadcast_to(r18_value, [$(12288)])
    tl.store($(candidate_vadd_2_ptr) + r18_z, r18_value)
  }

def candidate19 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let candidate_vmul_16_ptr : RegionName := "candidate_vmul_16"
  triton {
    r19_z = tl.arange($(12288))
    r19_value = (tl.load($(input0_ptr) + ((((r19_z / $(48)) % $(2)) * $(98304)) + (((r19_z / $(4)) % $(12)) * $(8192)) + (((r19_z / $(96)) % $(128)) * $(64)) + (r19_z % $(4)) + $(16)), dtype=tl.bfloat16) * tl.load($(candidate_vto_copy_1_ptr) + ((((r19_z / $(96)) % $(128)) * $(8)) + (r19_z % $(4))), dtype=tl.bfloat16))
    r19_value = r19_value.to(tl.bfloat16)
    r19_value = tl.broadcast_to(r19_value, [$(12288)])
    tl.store($(candidate_vmul_16_ptr) + r19_z, r19_value)
  }

def candidate20 : ComputeKernel :=
  let candidate_vmul_13_ptr : RegionName := "candidate_vmul_13"
  let candidate_vmul_16_ptr : RegionName := "candidate_vmul_16"
  let candidate_vadd_3_ptr : RegionName := "candidate_vadd_3"
  triton {
    r20_z = tl.arange($(12288))
    r20_value = (tl.load($(candidate_vmul_13_ptr) + ((((r20_z / $(96)) % $(128)) * $(96)) + (((r20_z / $(48)) % $(2)) * $(48)) + (((r20_z / $(4)) % $(12)) * $(4)) + (r20_z % $(4))), dtype=tl.bfloat16) + tl.load($(candidate_vmul_16_ptr) + ((((r20_z / $(96)) % $(128)) * $(96)) + (((r20_z / $(48)) % $(2)) * $(48)) + (((r20_z / $(4)) % $(12)) * $(4)) + (r20_z % $(4))), dtype=tl.bfloat16))
    r20_value = r20_value.to(tl.bfloat16)
    r20_value = tl.broadcast_to(r20_value, [$(12288)])
    tl.store($(candidate_vadd_3_ptr) + r20_z, r20_value)
  }

def candidate21 : ComputeKernel :=
  let candidate_vadd_2_ptr : RegionName := "candidate_vadd_2"
  let candidate_vslice_backward_ptr : RegionName := "candidate_vslice_backward"
  triton {
    r21_z = tl.arange($(24576))
    r21_value = tl.where((((r21_z % $(8)) >= $(1)) & ((r21_z % $(8)) < $(8)) & (((r21_z % $(8)) - $(1)) % $(2) == $(0))), tl.load($(candidate_vadd_2_ptr) + ((((r21_z / $(192)) % $(128)) * $(96)) + (((r21_z / $(96)) % $(2)) * $(48)) + (((r21_z / $(8)) % $(12)) * $(4)) + ((((r21_z % $(8)) - $(1)) / $(2)) % $(4))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r21_value = r21_value.to(tl.bfloat16)
    r21_value = tl.broadcast_to(r21_value, [$(24576)])
    tl.store($(candidate_vslice_backward_ptr) + r21_z, r21_value)
  }

def candidate22 : ComputeKernel :=
  let candidate_vadd_3_ptr : RegionName := "candidate_vadd_3"
  let candidate_vslice_backward_1_ptr : RegionName := "candidate_vslice_backward_1"
  triton {
    r22_z = tl.arange($(24576))
    r22_value = tl.where((((r22_z % $(8)) >= $(0)) & ((r22_z % $(8)) < $(8)) & (((r22_z % $(8)) - $(0)) % $(2) == $(0))), tl.load($(candidate_vadd_3_ptr) + ((((r22_z / $(192)) % $(128)) * $(96)) + (((r22_z / $(96)) % $(2)) * $(48)) + (((r22_z / $(8)) % $(12)) * $(4)) + ((((r22_z % $(8)) - $(0)) / $(2)) % $(4))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r22_value = r22_value.to(tl.bfloat16)
    r22_value = tl.broadcast_to(r22_value, [$(24576)])
    tl.store($(candidate_vslice_backward_1_ptr) + r22_z, r22_value)
  }

def candidate23 : ComputeKernel :=
  let candidate_vslice_backward_ptr : RegionName := "candidate_vslice_backward"
  let candidate_vslice_backward_1_ptr : RegionName := "candidate_vslice_backward_1"
  let candidate_vadd_4_ptr : RegionName := "candidate_vadd_4"
  triton {
    r23_z = tl.arange($(24576))
    r23_value = (tl.load($(candidate_vslice_backward_ptr) + ((((r23_z / $(192)) % $(128)) * $(192)) + (((r23_z / $(96)) % $(2)) * $(96)) + (((r23_z / $(8)) % $(12)) * $(8)) + (r23_z % $(8))), dtype=tl.bfloat16) + tl.load($(candidate_vslice_backward_1_ptr) + ((((r23_z / $(192)) % $(128)) * $(192)) + (((r23_z / $(96)) % $(2)) * $(96)) + (((r23_z / $(8)) % $(12)) * $(8)) + (r23_z % $(8))), dtype=tl.bfloat16))
    r23_value = r23_value.to(tl.bfloat16)
    r23_value = tl.broadcast_to(r23_value, [$(24576)])
    tl.store($(candidate_vadd_4_ptr) + r23_z, r23_value)
  }

def candidate24 : ComputeKernel :=
  let candidate_vadd_4_ptr : RegionName := "candidate_vadd_4"
  let candidate_vslice_backward_2_ptr : RegionName := "candidate_vslice_backward_2"
  triton {
    r24_z = tl.arange($(73728))
    r24_value = tl.where((((r24_z % $(24)) >= $(16)) & ((r24_z % $(24)) < $(24)) & (((r24_z % $(24)) - $(16)) % $(1) == $(0))), tl.load($(candidate_vadd_4_ptr) + ((((r24_z / $(576)) % $(128)) * $(192)) + (((r24_z / $(288)) % $(2)) * $(96)) + (((r24_z / $(24)) % $(12)) * $(8)) + (((r24_z % $(24)) - $(16)) % $(8))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r24_value = r24_value.to(tl.bfloat16)
    r24_value = tl.broadcast_to(r24_value, [$(73728)])
    tl.store($(candidate_vslice_backward_2_ptr) + r24_z, r24_value)
  }

def candidate25 : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_vslice_backward_3_ptr : RegionName := "candidate_vslice_backward_3"
  triton {
    r25_z = tl.arange($(73728))
    r25_value = tl.where((((r25_z % $(24)) >= $(0)) & ((r25_z % $(24)) < $(16)) & (((r25_z % $(24)) - $(0)) % $(1) == $(0))), tl.load($(input0_ptr) + ((((r25_z / $(288)) % $(2)) * $(98304)) + (((r25_z / $(24)) % $(12)) * $(8192)) + (((r25_z / $(576)) % $(128)) * $(64)) + (((r25_z % $(24)) - $(0)) % $(64))), dtype=tl.bfloat16), tl.cast(0.0, tl.bfloat16))
    r25_value = r25_value.to(tl.bfloat16)
    r25_value = tl.broadcast_to(r25_value, [$(73728)])
    tl.store($(candidate_vslice_backward_3_ptr) + r25_z, r25_value)
  }

def candidate26 : ComputeKernel :=
  let candidate_vslice_backward_2_ptr : RegionName := "candidate_vslice_backward_2"
  let candidate_vslice_backward_3_ptr : RegionName := "candidate_vslice_backward_3"
  let candidate_vadd_5_ptr : RegionName := "candidate_vadd_5"
  triton {
    r26_z = tl.arange($(73728))
    r26_value = (tl.load($(candidate_vslice_backward_2_ptr) + ((((r26_z / $(576)) % $(128)) * $(576)) + (((r26_z / $(288)) % $(2)) * $(288)) + (((r26_z / $(24)) % $(12)) * $(24)) + (r26_z % $(24))), dtype=tl.bfloat16) + tl.load($(candidate_vslice_backward_3_ptr) + ((((r26_z / $(576)) % $(128)) * $(576)) + (((r26_z / $(288)) % $(2)) * $(288)) + (((r26_z / $(24)) % $(12)) * $(24)) + (r26_z % $(24))), dtype=tl.bfloat16))
    r26_value = r26_value.to(tl.bfloat16)
    r26_value = tl.broadcast_to(r26_value, [$(73728)])
    tl.store($(candidate_vadd_5_ptr) + r26_z, r26_value)
  }

def candidate27 : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let candidate_vadd_5_ptr : RegionName := "candidate_vadd_5"
  triton {
    z = tl.arange($(73728))
    value = tl.load($(candidate_vadd_5_ptr) + ((((z / $(24)) % $(128)) * $(576)) + (((z / $(36864)) % $(2)) * $(288)) + (((z / $(3072)) % $(12)) * $(24)) + (z % $(24))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(73728)])
    tl.store($(out_ptr) + z, value)
  }

theorem candidate_source : VeriTile.Bench.PretrainKernels.local_mla_rope_fused_dq.Kernels.candidate.surfaceBody =
  (prefixCandidate) ++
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
  candidate27.surfaceBody := rfl

#axiomsClean candidate_source

end
end VeriTile.Triton.FP.MLARotary.QueryGradient
