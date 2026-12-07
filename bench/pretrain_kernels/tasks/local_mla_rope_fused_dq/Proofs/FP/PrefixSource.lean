import VeriTile.Triton.DSL
namespace VeriTile.Triton.FP.MLARotary.Prefix
open VeriTile Triton
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000

def original0 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r0_z = tl.arange($(4))
    r0_value = tl.toReal((tl.cast(r0_z, tl.int64) * tl.full([], $(2), dtype=tl.int64)))
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(4)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
  }

def original1 : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vdiv_ptr : RegionName := "vdiv"
  triton {
    r1_z = tl.arange($(4))
    r1_value = (tl.load($(vto_copy_ptr) + r1_z, dtype=tl.float32) / 8.0)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(4)])
    tl.store($(vdiv_ptr) + r1_z, r1_value)
  }

def original2 : ComputeKernel :=
  let vdiv_ptr : RegionName := "vdiv"
  let vpow_1_ptr : RegionName := "vpow_1"
  triton {
    r2_z = tl.arange($(4))
    r2_value = tl.extra.cuda.libdevice.pow($(10000), tl.load($(vdiv_ptr) + r2_z, dtype=tl.float32))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(4)])
    tl.store($(vpow_1_ptr) + r2_z, r2_value)
  }

def original3 : ComputeKernel :=
  let vpow_1_ptr : RegionName := "vpow_1"
  let vreciprocal_ptr : RegionName := "vreciprocal"
  triton {
    r3_z = tl.arange($(4))
    r3_value = 1.0 / tl.load($(vpow_1_ptr) + r3_z, dtype=tl.float32)
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(4)])
    tl.store($(vreciprocal_ptr) + r3_z, r3_value)
  }

def original4 : ComputeKernel :=
  let vreciprocal_ptr : RegionName := "vreciprocal"
  let vmul_ptr : RegionName := "vmul"
  triton {
    r4_z = tl.arange($(4))
    r4_value = (tl.load($(vreciprocal_ptr) + r4_z, dtype=tl.float32) * 1.0)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(4)])
    tl.store($(vmul_ptr) + r4_z, r4_value)
  }

def original5 : ComputeKernel :=
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  triton {
    r5_z = tl.arange($(128))
    r5_value = tl.toReal(tl.cast(r5_z, tl.int64))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(128)])
    tl.store($(vto_copy_4_ptr) + r5_z, r5_value)
  }

def original6 : ComputeKernel :=
  let vmul_ptr : RegionName := "vmul"
  let vto_copy_4_ptr : RegionName := "vto_copy_4"
  let vbmm_ptr : RegionName := "vbmm"
  triton {
    r6_row = tl.arange($(4))
    r6_col = tl.arange($(128))
    r6_lane = tl.arange($(1))
    for r6_group in range($(1)) {
      r6_left = tl.load($(vmul_ptr) + ((r6_row[:, None] + r6_lane[None, :]) % $(4)), dtype=tl.float32)
      r6_right = tl.load($(vto_copy_4_ptr) + (((r6_lane[:, None] * $(128)) + r6_col[None, :]) % $(128)), dtype=tl.float32)
      r6_value = tl.dot(r6_left, r6_right)
      r6_value = r6_value.to(tl.float32)
      tl.store($(vbmm_ptr) + ((r6_group * $(512)) + (r6_row[:, None] * $(128)) + r6_col[None, :]), r6_value)
    }
  }

def original7 : ComputeKernel :=
  let vbmm_ptr : RegionName := "vbmm"
  let vcat_2_ptr : RegionName := "vcat_2"
  triton {
    r7_z = tl.arange($(1024))
    r7_value = tl.where((r7_z % $(8)) < $(4), tl.load($(vbmm_ptr) + (((((r7_z % $(8)) - $(0)) % $(4)) * $(128)) + ((r7_z / $(8)) % $(128))), dtype=tl.float32), tl.load($(vbmm_ptr) + (((((r7_z % $(8)) - $(4)) % $(4)) * $(128)) + ((r7_z / $(8)) % $(128))), dtype=tl.float32))
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(1024)])
    tl.store($(vcat_2_ptr) + r7_z, r7_value)
  }

def original8 : ComputeKernel :=
  let vcat_2_ptr : RegionName := "vcat_2"
  let vcos_1_ptr : RegionName := "vcos_1"
  triton {
    r8_z = tl.arange($(1024))
    r8_value = tl.cos(tl.load($(vcat_2_ptr) + ((((r8_z / $(8)) % $(128)) * $(8)) + (r8_z % $(8))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(1024)])
    tl.store($(vcos_1_ptr) + r8_z, r8_value)
  }

def original9 : ComputeKernel :=
  let vcos_1_ptr : RegionName := "vcos_1"
  let vmul_5_ptr : RegionName := "vmul_5"
  triton {
    r9_z = tl.arange($(1024))
    r9_value = (tl.load($(vcos_1_ptr) + ((((r9_z / $(8)) % $(128)) * $(8)) + (r9_z % $(8))), dtype=tl.float32) * 1.25)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(1024)])
    tl.store($(vmul_5_ptr) + r9_z, r9_value)
  }

def original10 : ComputeKernel :=
  let vcat_2_ptr : RegionName := "vcat_2"
  let vsin_1_ptr : RegionName := "vsin_1"
  triton {
    r10_z = tl.arange($(1024))
    r10_value = tl.sin(tl.load($(vcat_2_ptr) + ((((r10_z / $(8)) % $(128)) * $(8)) + (r10_z % $(8))), dtype=tl.float32))
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(1024)])
    tl.store($(vsin_1_ptr) + r10_z, r10_value)
  }

def original11 : ComputeKernel :=
  let vsin_1_ptr : RegionName := "vsin_1"
  let vmul_6_ptr : RegionName := "vmul_6"
  triton {
    r11_z = tl.arange($(1024))
    r11_value = (tl.load($(vsin_1_ptr) + ((((r11_z / $(8)) % $(128)) * $(8)) + (r11_z % $(8))), dtype=tl.float32) * 1.25)
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(1024)])
    tl.store($(vmul_6_ptr) + r11_z, r11_value)
  }

def original12 : ComputeKernel :=
  let vmul_5_ptr : RegionName := "vmul_5"
  let vto_copy_5_ptr : RegionName := "vto_copy_5"
  triton {
    r12_z = tl.arange($(1024))
    r12_value = tl.load($(vmul_5_ptr) + ((((r12_z / $(8)) % $(128)) * $(8)) + (r12_z % $(8))), dtype=tl.float32)
    r12_value = r12_value.to(tl.bfloat16)
    r12_value = tl.broadcast_to(r12_value, [$(1024)])
    tl.store($(vto_copy_5_ptr) + r12_z, r12_value)
  }

def original13 : ComputeKernel :=
  let vmul_6_ptr : RegionName := "vmul_6"
  let vto_copy_6_ptr : RegionName := "vto_copy_6"
  triton {
    r13_z = tl.arange($(1024))
    r13_value = tl.load($(vmul_6_ptr) + ((((r13_z / $(8)) % $(128)) * $(8)) + (r13_z % $(8))), dtype=tl.float32)
    r13_value = r13_value.to(tl.bfloat16)
    r13_value = tl.broadcast_to(r13_value, [$(1024)])
    tl.store($(vto_copy_6_ptr) + r13_z, r13_value)
  }

def candidate0 : ComputeKernel :=
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  triton {
    r0_z = tl.arange($(4))
    r0_value = tl.toReal((tl.cast(r0_z, tl.int64) * tl.full([], $(2), dtype=tl.int64)))
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(4)])
    tl.store($(candidate_vto_copy_ptr) + r0_z, r0_value)
  }

def candidate1 : ComputeKernel :=
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  triton {
    r1_z = tl.arange($(4))
    r1_value = (tl.load($(candidate_vto_copy_ptr) + r1_z, dtype=tl.float32) / 8.0)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(4)])
    tl.store($(candidate_vdiv_ptr) + r1_z, r1_value)
  }

def candidate2 : ComputeKernel :=
  let candidate_vdiv_ptr : RegionName := "candidate_vdiv"
  let candidate_vpow_1_ptr : RegionName := "candidate_vpow_1"
  triton {
    r2_z = tl.arange($(4))
    r2_value = tl.extra.cuda.libdevice.pow($(10000), tl.load($(candidate_vdiv_ptr) + r2_z, dtype=tl.float32))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(4)])
    tl.store($(candidate_vpow_1_ptr) + r2_z, r2_value)
  }

def candidate3 : ComputeKernel :=
  let candidate_vpow_1_ptr : RegionName := "candidate_vpow_1"
  let candidate_vreciprocal_ptr : RegionName := "candidate_vreciprocal"
  triton {
    r3_z = tl.arange($(4))
    r3_value = 1.0 / tl.load($(candidate_vpow_1_ptr) + r3_z, dtype=tl.float32)
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(4)])
    tl.store($(candidate_vreciprocal_ptr) + r3_z, r3_value)
  }

def candidate4 : ComputeKernel :=
  let candidate_vreciprocal_ptr : RegionName := "candidate_vreciprocal"
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  triton {
    r4_z = tl.arange($(4))
    r4_value = (tl.load($(candidate_vreciprocal_ptr) + r4_z, dtype=tl.float32) * 1.0)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(4)])
    tl.store($(candidate_vmul_ptr) + r4_z, r4_value)
  }

def candidate5 : ComputeKernel :=
  let candidate_vmul_ptr : RegionName := "candidate_vmul"
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  triton {
    r5_z = tl.arange($(512))
    r5_value = (((r5_z / $(4)) % $(128)) * tl.load($(candidate_vmul_ptr) + (r5_z % $(4)), dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(512)])
    tl.store($(candidate_vmul_1_ptr) + r5_z, r5_value)
  }

def candidate6 : ComputeKernel :=
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  let candidate_vcat_ptr : RegionName := "candidate_vcat"
  triton {
    r6_z = tl.arange($(1024))
    r6_value = tl.where((r6_z % $(8)) < $(4), tl.load($(candidate_vmul_1_ptr) + ((((r6_z / $(8)) % $(128)) * $(4)) + (((r6_z % $(8)) - $(0)) % $(4))), dtype=tl.float32), tl.load($(candidate_vmul_1_ptr) + ((((r6_z / $(8)) % $(128)) * $(4)) + (((r6_z % $(8)) - $(4)) % $(4))), dtype=tl.float32))
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(1024)])
    tl.store($(candidate_vcat_ptr) + r6_z, r6_value)
  }

def candidate7 : ComputeKernel :=
  let candidate_vcat_ptr : RegionName := "candidate_vcat"
  let candidate_vcos_ptr : RegionName := "candidate_vcos"
  triton {
    r7_z = tl.arange($(1024))
    r7_value = tl.cos(tl.load($(candidate_vcat_ptr) + ((((r7_z / $(8)) % $(128)) * $(8)) + (r7_z % $(8))), dtype=tl.float32))
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(1024)])
    tl.store($(candidate_vcos_ptr) + r7_z, r7_value)
  }

def candidate8 : ComputeKernel :=
  let candidate_vcos_ptr : RegionName := "candidate_vcos"
  let candidate_vmul_2_ptr : RegionName := "candidate_vmul_2"
  triton {
    r8_z = tl.arange($(1024))
    r8_value = (tl.load($(candidate_vcos_ptr) + ((((r8_z / $(8)) % $(128)) * $(8)) + (r8_z % $(8))), dtype=tl.float32) * 1.25)
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(1024)])
    tl.store($(candidate_vmul_2_ptr) + r8_z, r8_value)
  }

def candidate9 : ComputeKernel :=
  let candidate_vmul_2_ptr : RegionName := "candidate_vmul_2"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  triton {
    r9_z = tl.arange($(1024))
    r9_value = tl.load($(candidate_vmul_2_ptr) + ((((r9_z / $(8)) % $(128)) * $(8)) + (r9_z % $(8))), dtype=tl.float32)
    r9_value = r9_value.to(tl.bfloat16)
    r9_value = tl.broadcast_to(r9_value, [$(1024)])
    tl.store($(candidate_vto_copy_1_ptr) + r9_z, r9_value)
  }

def candidate10 : ComputeKernel :=
  let candidate_vmul_1_ptr : RegionName := "candidate_vmul_1"
  let candidate_vcat_1_ptr : RegionName := "candidate_vcat_1"
  triton {
    r10_z = tl.arange($(1024))
    r10_value = tl.where((r10_z % $(8)) < $(4), tl.load($(candidate_vmul_1_ptr) + ((((r10_z / $(8)) % $(128)) * $(4)) + (((r10_z % $(8)) - $(0)) % $(4))), dtype=tl.float32), tl.load($(candidate_vmul_1_ptr) + ((((r10_z / $(8)) % $(128)) * $(4)) + (((r10_z % $(8)) - $(4)) % $(4))), dtype=tl.float32))
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(1024)])
    tl.store($(candidate_vcat_1_ptr) + r10_z, r10_value)
  }

def candidate11 : ComputeKernel :=
  let candidate_vcat_1_ptr : RegionName := "candidate_vcat_1"
  let candidate_vsin_ptr : RegionName := "candidate_vsin"
  triton {
    r11_z = tl.arange($(1024))
    r11_value = tl.sin(tl.load($(candidate_vcat_1_ptr) + ((((r11_z / $(8)) % $(128)) * $(8)) + (r11_z % $(8))), dtype=tl.float32))
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(1024)])
    tl.store($(candidate_vsin_ptr) + r11_z, r11_value)
  }

def candidate12 : ComputeKernel :=
  let candidate_vsin_ptr : RegionName := "candidate_vsin"
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  triton {
    r12_z = tl.arange($(1024))
    r12_value = (tl.load($(candidate_vsin_ptr) + ((((r12_z / $(8)) % $(128)) * $(8)) + (r12_z % $(8))), dtype=tl.float32) * 1.25)
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(1024)])
    tl.store($(candidate_vmul_3_ptr) + r12_z, r12_value)
  }

def candidate13 : ComputeKernel :=
  let candidate_vmul_3_ptr : RegionName := "candidate_vmul_3"
  let candidate_vto_copy_2_ptr : RegionName := "candidate_vto_copy_2"
  triton {
    r13_z = tl.arange($(1024))
    r13_value = tl.load($(candidate_vmul_3_ptr) + ((((r13_z / $(8)) % $(128)) * $(8)) + (r13_z % $(8))), dtype=tl.float32)
    r13_value = r13_value.to(tl.bfloat16)
    r13_value = tl.broadcast_to(r13_value, [$(1024)])
    tl.store($(candidate_vto_copy_2_ptr) + r13_z, r13_value)
  }

def prefixOriginal : List ComputeStmt :=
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
    original13.surfaceBody

def prefixCandidate : List ComputeStmt :=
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
    candidate13.surfaceBody

end
end VeriTile.Triton.FP.MLARotary.Prefix
