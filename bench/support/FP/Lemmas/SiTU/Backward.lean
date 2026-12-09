import bench.support.FP.PointwiseScratch

/-! Complete execution equivalence of the unchanged pointwise memory graph.
Each source stage is copied verbatim. The source decomposition, every read
address, complete output and finite exterior frame are proved in Lean. -/
namespace VeriTile.Triton.FP.SiTUBackwardFamily
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (a b : ℝ) (candidate : Bool) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let input1_ptr : RegionName := "input1"
  let out_ptr : RegionName := "out"
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  let vdiv_ptr : RegionName := if candidate then "candidate_vdiv" else "vdiv"
  let vtanh_ptr : RegionName := if candidate then "candidate_vtanh" else "vtanh"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  let vdiv_1_ptr : RegionName := if candidate then "candidate_vdiv_1" else "vdiv_1"
  let vtanh_1_ptr : RegionName := if candidate then "candidate_vtanh_1" else "vtanh_1"
  let vmul_2_ptr : RegionName := if candidate then "candidate_vmul_2" else "vmul_2"
  let vto_copy_3_ptr : RegionName := if candidate then "candidate_vto_copy_3" else "vto_copy_3"
  let vmul_4_ptr : RegionName := if candidate then "candidate_vmul_4" else "vmul_4"
  let vmul_5_ptr : RegionName := if candidate then "candidate_vmul_5" else "vmul_5"
  let vmul_6_ptr : RegionName := if candidate then "candidate_vmul_6" else "vmul_6"
  let vtanh_backward_ptr : RegionName := if candidate then "candidate_vtanh_backward" else "vtanh_backward"
  let vdiv_2_ptr : RegionName := if candidate then "candidate_vdiv_2" else "vdiv_2"
  let vmul_7_ptr : RegionName := if candidate then "candidate_vmul_7" else "vmul_7"
  let vmul_8_ptr : RegionName := if candidate then "candidate_vmul_8" else "vmul_8"
  let vsigmoid_backward_ptr : RegionName := if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward"
  let vmul_9_ptr : RegionName := if candidate then "candidate_vmul_9" else "vmul_9"
  let vtanh_backward_1_ptr : RegionName := if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1"
  let vdiv_3_ptr : RegionName := if candidate then "candidate_vdiv_3" else "vdiv_3"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  let vto_copy_4_ptr : RegionName := if candidate then "candidate_vto_copy_4" else "vto_copy_4"
  let vto_copy_5_ptr : RegionName := if candidate then "candidate_vto_copy_5" else "vto_copy_5"
  let vcat_ptr : RegionName := if candidate then "candidate_vcat" else "vcat"
  triton {
    r0_z = tl.arange($(1572864))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(786432)) % $(2)) * $(1572864)) + (((r0_z / $(6144)) % $(128)) * $(12288)) + (r0_z % $(6144))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(1572864)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(1572864))
    r1_value = tl.load($(input0_ptr) + ((((r1_z / $(786432)) % $(2)) * $(1572864)) + (((r1_z / $(6144)) % $(128)) * $(12288)) + (r1_z % $(6144)) + $(6144)), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(1572864)])
    tl.store($(vto_copy_1_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(1572864))
    r2_value = (tl.load($(vto_copy_ptr) + ((((r2_z / $(786432)) % $(2)) * $(786432)) + (((r2_z / $(6144)) % $(128)) * $(6144)) + (r2_z % $(6144))), dtype=tl.float32) / $((a : ℝ)))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(1572864)])
    tl.store($(vdiv_ptr) + r2_z, r2_value)
    r3_z = tl.arange($(1572864))
    r3_value = tl.tanh(tl.load($(vdiv_ptr) + ((((r3_z / $(786432)) % $(2)) * $(786432)) + (((r3_z / $(6144)) % $(128)) * $(6144)) + (r3_z % $(6144))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(1572864)])
    tl.store($(vtanh_ptr) + r3_z, r3_value)
    r4_z = tl.arange($(1572864))
    r4_value = (tl.load($(vtanh_ptr) + ((((r4_z / $(786432)) % $(2)) * $(786432)) + (((r4_z / $(6144)) % $(128)) * $(6144)) + (r4_z % $(6144))), dtype=tl.float32) * $((a : ℝ)))
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(1572864)])
    tl.store($(vmul_ptr) + r4_z, r4_value)
    r5_z = tl.arange($(1572864))
    r5_value = tl.sigmoid(tl.load($(vto_copy_ptr) + ((((r5_z / $(786432)) % $(2)) * $(786432)) + (((r5_z / $(6144)) % $(128)) * $(6144)) + (r5_z % $(6144))), dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(1572864)])
    tl.store($(vsigmoid_ptr) + r5_z, r5_value)
    r6_z = tl.arange($(1572864))
    r6_value = (tl.load($(vmul_ptr) + ((((r6_z / $(786432)) % $(2)) * $(786432)) + (((r6_z / $(6144)) % $(128)) * $(6144)) + (r6_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r6_z / $(786432)) % $(2)) * $(786432)) + (((r6_z / $(6144)) % $(128)) * $(6144)) + (r6_z % $(6144))), dtype=tl.float32))
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(1572864)])
    tl.store($(vmul_1_ptr) + r6_z, r6_value)
    r7_z = tl.arange($(1572864))
    r7_value = (tl.load($(vto_copy_1_ptr) + ((((r7_z / $(786432)) % $(2)) * $(786432)) + (((r7_z / $(6144)) % $(128)) * $(6144)) + (r7_z % $(6144))), dtype=tl.float32) / $((b : ℝ)))
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(1572864)])
    tl.store($(vdiv_1_ptr) + r7_z, r7_value)
    r8_z = tl.arange($(1572864))
    r8_value = tl.tanh(tl.load($(vdiv_1_ptr) + ((((r8_z / $(786432)) % $(2)) * $(786432)) + (((r8_z / $(6144)) % $(128)) * $(6144)) + (r8_z % $(6144))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(1572864)])
    tl.store($(vtanh_1_ptr) + r8_z, r8_value)
    r9_z = tl.arange($(1572864))
    r9_value = (tl.load($(vtanh_1_ptr) + ((((r9_z / $(786432)) % $(2)) * $(786432)) + (((r9_z / $(6144)) % $(128)) * $(6144)) + (r9_z % $(6144))), dtype=tl.float32) * $((b : ℝ)))
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(1572864)])
    tl.store($(vmul_2_ptr) + r9_z, r9_value)
    r10_z = tl.arange($(1572864))
    r10_value = tl.load($(input1_ptr) + ((((r10_z / $(786432)) % $(2)) * $(786432)) + (((r10_z / $(6144)) % $(128)) * $(6144)) + (r10_z % $(6144))), dtype=tl.bfloat16)
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(1572864)])
    tl.store($(vto_copy_3_ptr) + r10_z, r10_value)
    r11_z = tl.arange($(1572864))
    r11_value = (tl.load($(vto_copy_3_ptr) + ((((r11_z / $(786432)) % $(2)) * $(786432)) + (((r11_z / $(6144)) % $(128)) * $(6144)) + (r11_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_1_ptr) + ((((r11_z / $(786432)) % $(2)) * $(786432)) + (((r11_z / $(6144)) % $(128)) * $(6144)) + (r11_z % $(6144))), dtype=tl.float32))
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(1572864)])
    tl.store($(vmul_4_ptr) + r11_z, r11_value)
    r12_z = tl.arange($(1572864))
    r12_value = (tl.load($(vto_copy_3_ptr) + ((((r12_z / $(786432)) % $(2)) * $(786432)) + (((r12_z / $(6144)) % $(128)) * $(6144)) + (r12_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_2_ptr) + ((((r12_z / $(786432)) % $(2)) * $(786432)) + (((r12_z / $(6144)) % $(128)) * $(6144)) + (r12_z % $(6144))), dtype=tl.float32))
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(1572864)])
    tl.store($(vmul_5_ptr) + r12_z, r12_value)
    r13_z = tl.arange($(1572864))
    r13_value = (tl.load($(vmul_4_ptr) + ((((r13_z / $(786432)) % $(2)) * $(786432)) + (((r13_z / $(6144)) % $(128)) * $(6144)) + (r13_z % $(6144))), dtype=tl.float32) * $((b : ℝ)))
    r13_value = r13_value.to(tl.float32)
    r13_value = tl.broadcast_to(r13_value, [$(1572864)])
    tl.store($(vmul_6_ptr) + r13_z, r13_value)
    r14_z = tl.arange($(1572864))
    r14_value = (tl.load($(vmul_6_ptr) + ((((r14_z / $(786432)) % $(2)) * $(786432)) + (((r14_z / $(6144)) % $(128)) * $(6144)) + (r14_z % $(6144))), dtype=tl.float32) * ($(1) - tl.load($(vtanh_1_ptr) + ((((r14_z / $(786432)) % $(2)) * $(786432)) + (((r14_z / $(6144)) % $(128)) * $(6144)) + (r14_z % $(6144))), dtype=tl.float32) * tl.load($(vtanh_1_ptr) + ((((r14_z / $(786432)) % $(2)) * $(786432)) + (((r14_z / $(6144)) % $(128)) * $(6144)) + (r14_z % $(6144))), dtype=tl.float32)))
    r14_value = r14_value.to(tl.float32)
    r14_value = tl.broadcast_to(r14_value, [$(1572864)])
    tl.store($(vtanh_backward_ptr) + r14_z, r14_value)
    r15_z = tl.arange($(1572864))
    r15_value = (tl.load($(vtanh_backward_ptr) + ((((r15_z / $(786432)) % $(2)) * $(786432)) + (((r15_z / $(6144)) % $(128)) * $(6144)) + (r15_z % $(6144))), dtype=tl.float32) / $((b : ℝ)))
    r15_value = r15_value.to(tl.float32)
    r15_value = tl.broadcast_to(r15_value, [$(1572864)])
    tl.store($(vdiv_2_ptr) + r15_z, r15_value)
    r16_z = tl.arange($(1572864))
    r16_value = (tl.load($(vmul_5_ptr) + ((((r16_z / $(786432)) % $(2)) * $(786432)) + (((r16_z / $(6144)) % $(128)) * $(6144)) + (r16_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_ptr) + ((((r16_z / $(786432)) % $(2)) * $(786432)) + (((r16_z / $(6144)) % $(128)) * $(6144)) + (r16_z % $(6144))), dtype=tl.float32))
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(1572864)])
    tl.store($(vmul_7_ptr) + r16_z, r16_value)
    r17_z = tl.arange($(1572864))
    r17_value = (tl.load($(vmul_5_ptr) + ((((r17_z / $(786432)) % $(2)) * $(786432)) + (((r17_z / $(6144)) % $(128)) * $(6144)) + (r17_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r17_z / $(786432)) % $(2)) * $(786432)) + (((r17_z / $(6144)) % $(128)) * $(6144)) + (r17_z % $(6144))), dtype=tl.float32))
    r17_value = r17_value.to(tl.float32)
    r17_value = tl.broadcast_to(r17_value, [$(1572864)])
    tl.store($(vmul_8_ptr) + r17_z, r17_value)
    r18_z = tl.arange($(1572864))
    r18_value = (tl.load($(vmul_7_ptr) + ((((r18_z / $(786432)) % $(2)) * $(786432)) + (((r18_z / $(6144)) % $(128)) * $(6144)) + (r18_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r18_z / $(786432)) % $(2)) * $(786432)) + (((r18_z / $(6144)) % $(128)) * $(6144)) + (r18_z % $(6144))), dtype=tl.float32) * ($(1) - tl.load($(vsigmoid_ptr) + ((((r18_z / $(786432)) % $(2)) * $(786432)) + (((r18_z / $(6144)) % $(128)) * $(6144)) + (r18_z % $(6144))), dtype=tl.float32)))
    r18_value = r18_value.to(tl.float32)
    r18_value = tl.broadcast_to(r18_value, [$(1572864)])
    tl.store($(vsigmoid_backward_ptr) + r18_z, r18_value)
    r19_z = tl.arange($(1572864))
    r19_value = (tl.load($(vmul_8_ptr) + ((((r19_z / $(786432)) % $(2)) * $(786432)) + (((r19_z / $(6144)) % $(128)) * $(6144)) + (r19_z % $(6144))), dtype=tl.float32) * $((a : ℝ)))
    r19_value = r19_value.to(tl.float32)
    r19_value = tl.broadcast_to(r19_value, [$(1572864)])
    tl.store($(vmul_9_ptr) + r19_z, r19_value)
    r20_z = tl.arange($(1572864))
    r20_value = (tl.load($(vmul_9_ptr) + ((((r20_z / $(786432)) % $(2)) * $(786432)) + (((r20_z / $(6144)) % $(128)) * $(6144)) + (r20_z % $(6144))), dtype=tl.float32) * ($(1) - tl.load($(vtanh_ptr) + ((((r20_z / $(786432)) % $(2)) * $(786432)) + (((r20_z / $(6144)) % $(128)) * $(6144)) + (r20_z % $(6144))), dtype=tl.float32) * tl.load($(vtanh_ptr) + ((((r20_z / $(786432)) % $(2)) * $(786432)) + (((r20_z / $(6144)) % $(128)) * $(6144)) + (r20_z % $(6144))), dtype=tl.float32)))
    r20_value = r20_value.to(tl.float32)
    r20_value = tl.broadcast_to(r20_value, [$(1572864)])
    tl.store($(vtanh_backward_1_ptr) + r20_z, r20_value)
    r21_z = tl.arange($(1572864))
    r21_value = (tl.load($(vtanh_backward_1_ptr) + ((((r21_z / $(786432)) % $(2)) * $(786432)) + (((r21_z / $(6144)) % $(128)) * $(6144)) + (r21_z % $(6144))), dtype=tl.float32) / $((a : ℝ)))
    r21_value = r21_value.to(tl.float32)
    r21_value = tl.broadcast_to(r21_value, [$(1572864)])
    tl.store($(vdiv_3_ptr) + r21_z, r21_value)
    r22_z = tl.arange($(1572864))
    r22_value = (tl.load($(vsigmoid_backward_ptr) + ((((r22_z / $(786432)) % $(2)) * $(786432)) + (((r22_z / $(6144)) % $(128)) * $(6144)) + (r22_z % $(6144))), dtype=tl.float32) + tl.load($(vdiv_3_ptr) + ((((r22_z / $(786432)) % $(2)) * $(786432)) + (((r22_z / $(6144)) % $(128)) * $(6144)) + (r22_z % $(6144))), dtype=tl.float32))
    r22_value = r22_value.to(tl.float32)
    r22_value = tl.broadcast_to(r22_value, [$(1572864)])
    tl.store($(vadd_ptr) + r22_z, r22_value)
    r23_z = tl.arange($(1572864))
    r23_value = tl.load($(vdiv_2_ptr) + ((((r23_z / $(786432)) % $(2)) * $(786432)) + (((r23_z / $(6144)) % $(128)) * $(6144)) + (r23_z % $(6144))), dtype=tl.float32)
    r23_value = r23_value.to(tl.bfloat16)
    r23_value = tl.broadcast_to(r23_value, [$(1572864)])
    tl.store($(vto_copy_4_ptr) + r23_z, r23_value)
    r24_z = tl.arange($(1572864))
    r24_value = tl.load($(vadd_ptr) + ((((r24_z / $(786432)) % $(2)) * $(786432)) + (((r24_z / $(6144)) % $(128)) * $(6144)) + (r24_z % $(6144))), dtype=tl.float32)
    r24_value = r24_value.to(tl.bfloat16)
    r24_value = tl.broadcast_to(r24_value, [$(1572864)])
    tl.store($(vto_copy_5_ptr) + r24_z, r24_value)
    r25_z = tl.arange($(3145728))
    r25_value = tl.where((r25_z % $(12288)) < $(6144), tl.load($(vto_copy_5_ptr) + ((((r25_z / $(1572864)) % $(2)) * $(786432)) + (((r25_z / $(12288)) % $(128)) * $(6144)) + (((r25_z % $(12288)) - $(0)) % $(6144))), dtype=tl.bfloat16), tl.load($(vto_copy_4_ptr) + ((((r25_z / $(1572864)) % $(2)) * $(786432)) + (((r25_z / $(12288)) % $(128)) * $(6144)) + (((r25_z % $(12288)) - $(6144)) % $(6144))), dtype=tl.bfloat16))
    r25_value = r25_value.to(tl.bfloat16)
    r25_value = tl.broadcast_to(r25_value, [$(3145728)])
    tl.store($(vcat_ptr) + r25_z, r25_value)
    z = tl.arange($(3145728))
    value = tl.load($(vcat_ptr) + ((((z / $(1572864)) % $(2)) * $(1572864)) + (((z / $(12288)) % $(128)) * $(12288)) + (z % $(12288))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(3145728)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(786432)) % $(2)) * $(1572864)) + (((r0_z / $(6144)) % $(128)) * $(12288)) + (r0_z % $(6144))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
  }

def stage0Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage0 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage0, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage1 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  triton {
    r1_z = tl.arange($(n))
    r1_value = tl.load($(input0_ptr) + ((((r1_z / $(786432)) % $(2)) * $(1572864)) + (((r1_z / $(6144)) % $(128)) * $(12288)) + (r1_z % $(6144)) + $(6144)), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r1_z, r1_value)
  }

def stage1Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage1 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage1, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage2 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  let vdiv_ptr : RegionName := if candidate then "candidate_vdiv" else "vdiv"
  triton {
    r2_z = tl.arange($(n))
    r2_value = (tl.load($(vto_copy_ptr) + ((((r2_z / $(786432)) % $(2)) * $(786432)) + (((r2_z / $(6144)) % $(128)) * $(6144)) + (r2_z % $(6144))), dtype=tl.float32) / $((a : ℝ)))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vdiv_ptr) + r2_z, r2_value)
  }

def stage2Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage2 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage2, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage3 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vdiv_ptr : RegionName := if candidate then "candidate_vdiv" else "vdiv"
  let vtanh_ptr : RegionName := if candidate then "candidate_vtanh" else "vtanh"
  triton {
    r3_z = tl.arange($(n))
    r3_value = tl.tanh(tl.load($(vdiv_ptr) + ((((r3_z / $(786432)) % $(2)) * $(786432)) + (((r3_z / $(6144)) % $(128)) * $(6144)) + (r3_z % $(6144))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vtanh_ptr) + r3_z, r3_value)
  }

def stage3Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage3 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage3, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage4 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vtanh_ptr : RegionName := if candidate then "candidate_vtanh" else "vtanh"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  triton {
    r4_z = tl.arange($(n))
    r4_value = (tl.load($(vtanh_ptr) + ((((r4_z / $(786432)) % $(2)) * $(786432)) + (((r4_z / $(6144)) % $(128)) * $(6144)) + (r4_z % $(6144))), dtype=tl.float32) * $((a : ℝ)))
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(vmul_ptr) + r4_z, r4_value)
  }

def stage4Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage4 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage4, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage5 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  triton {
    r5_z = tl.arange($(n))
    r5_value = tl.sigmoid(tl.load($(vto_copy_ptr) + ((((r5_z / $(786432)) % $(2)) * $(786432)) + (((r5_z / $(6144)) % $(128)) * $(6144)) + (r5_z % $(6144))), dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(n)])
    tl.store($(vsigmoid_ptr) + r5_z, r5_value)
  }

def stage5Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage5 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage5, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage6 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  triton {
    r6_z = tl.arange($(n))
    r6_value = (tl.load($(vmul_ptr) + ((((r6_z / $(786432)) % $(2)) * $(786432)) + (((r6_z / $(6144)) % $(128)) * $(6144)) + (r6_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r6_z / $(786432)) % $(2)) * $(786432)) + (((r6_z / $(6144)) % $(128)) * $(6144)) + (r6_z % $(6144))), dtype=tl.float32))
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(n)])
    tl.store($(vmul_1_ptr) + r6_z, r6_value)
  }

def stage6Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage6 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage6, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage7 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  let vdiv_1_ptr : RegionName := if candidate then "candidate_vdiv_1" else "vdiv_1"
  triton {
    r7_z = tl.arange($(n))
    r7_value = (tl.load($(vto_copy_1_ptr) + ((((r7_z / $(786432)) % $(2)) * $(786432)) + (((r7_z / $(6144)) % $(128)) * $(6144)) + (r7_z % $(6144))), dtype=tl.float32) / $((b : ℝ)))
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(n)])
    tl.store($(vdiv_1_ptr) + r7_z, r7_value)
  }

def stage7Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage7 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage7, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage8 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vdiv_1_ptr : RegionName := if candidate then "candidate_vdiv_1" else "vdiv_1"
  let vtanh_1_ptr : RegionName := if candidate then "candidate_vtanh_1" else "vtanh_1"
  triton {
    r8_z = tl.arange($(n))
    r8_value = tl.tanh(tl.load($(vdiv_1_ptr) + ((((r8_z / $(786432)) % $(2)) * $(786432)) + (((r8_z / $(6144)) % $(128)) * $(6144)) + (r8_z % $(6144))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(n)])
    tl.store($(vtanh_1_ptr) + r8_z, r8_value)
  }

def stage8Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage8 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage8, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage9 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vtanh_1_ptr : RegionName := if candidate then "candidate_vtanh_1" else "vtanh_1"
  let vmul_2_ptr : RegionName := if candidate then "candidate_vmul_2" else "vmul_2"
  triton {
    r9_z = tl.arange($(n))
    r9_value = (tl.load($(vtanh_1_ptr) + ((((r9_z / $(786432)) % $(2)) * $(786432)) + (((r9_z / $(6144)) % $(128)) * $(6144)) + (r9_z % $(6144))), dtype=tl.float32) * $((b : ℝ)))
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(n)])
    tl.store($(vmul_2_ptr) + r9_z, r9_value)
  }

def stage9Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage9 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage9, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage10 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input1_ptr : RegionName := "input1"
  let vto_copy_3_ptr : RegionName := if candidate then "candidate_vto_copy_3" else "vto_copy_3"
  triton {
    r10_z = tl.arange($(n))
    r10_value = tl.load($(input1_ptr) + ((((r10_z / $(786432)) % $(2)) * $(786432)) + (((r10_z / $(6144)) % $(128)) * $(6144)) + (r10_z % $(6144))), dtype=tl.bfloat16)
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(n)])
    tl.store($(vto_copy_3_ptr) + r10_z, r10_value)
  }

def stage10Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage10 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage10, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage11 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  let vto_copy_3_ptr : RegionName := if candidate then "candidate_vto_copy_3" else "vto_copy_3"
  let vmul_4_ptr : RegionName := if candidate then "candidate_vmul_4" else "vmul_4"
  triton {
    r11_z = tl.arange($(n))
    r11_value = (tl.load($(vto_copy_3_ptr) + ((((r11_z / $(786432)) % $(2)) * $(786432)) + (((r11_z / $(6144)) % $(128)) * $(6144)) + (r11_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_1_ptr) + ((((r11_z / $(786432)) % $(2)) * $(786432)) + (((r11_z / $(6144)) % $(128)) * $(6144)) + (r11_z % $(6144))), dtype=tl.float32))
    r11_value = r11_value.to(tl.float32)
    r11_value = tl.broadcast_to(r11_value, [$(n)])
    tl.store($(vmul_4_ptr) + r11_z, r11_value)
  }

def stage11Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage11 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage11, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage12 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_2_ptr : RegionName := if candidate then "candidate_vmul_2" else "vmul_2"
  let vto_copy_3_ptr : RegionName := if candidate then "candidate_vto_copy_3" else "vto_copy_3"
  let vmul_5_ptr : RegionName := if candidate then "candidate_vmul_5" else "vmul_5"
  triton {
    r12_z = tl.arange($(n))
    r12_value = (tl.load($(vto_copy_3_ptr) + ((((r12_z / $(786432)) % $(2)) * $(786432)) + (((r12_z / $(6144)) % $(128)) * $(6144)) + (r12_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_2_ptr) + ((((r12_z / $(786432)) % $(2)) * $(786432)) + (((r12_z / $(6144)) % $(128)) * $(6144)) + (r12_z % $(6144))), dtype=tl.float32))
    r12_value = r12_value.to(tl.float32)
    r12_value = tl.broadcast_to(r12_value, [$(n)])
    tl.store($(vmul_5_ptr) + r12_z, r12_value)
  }

def stage12Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage12 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage12, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage13 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_4_ptr : RegionName := if candidate then "candidate_vmul_4" else "vmul_4"
  let vmul_6_ptr : RegionName := if candidate then "candidate_vmul_6" else "vmul_6"
  triton {
    r13_z = tl.arange($(n))
    r13_value = (tl.load($(vmul_4_ptr) + ((((r13_z / $(786432)) % $(2)) * $(786432)) + (((r13_z / $(6144)) % $(128)) * $(6144)) + (r13_z % $(6144))), dtype=tl.float32) * $((b : ℝ)))
    r13_value = r13_value.to(tl.float32)
    r13_value = tl.broadcast_to(r13_value, [$(n)])
    tl.store($(vmul_6_ptr) + r13_z, r13_value)
  }

def stage13Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage13 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage13, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage14 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vtanh_1_ptr : RegionName := if candidate then "candidate_vtanh_1" else "vtanh_1"
  let vmul_6_ptr : RegionName := if candidate then "candidate_vmul_6" else "vmul_6"
  let vtanh_backward_ptr : RegionName := if candidate then "candidate_vtanh_backward" else "vtanh_backward"
  triton {
    r14_z = tl.arange($(n))
    r14_value = (tl.load($(vmul_6_ptr) + ((((r14_z / $(786432)) % $(2)) * $(786432)) + (((r14_z / $(6144)) % $(128)) * $(6144)) + (r14_z % $(6144))), dtype=tl.float32) * ($(1) - tl.load($(vtanh_1_ptr) + ((((r14_z / $(786432)) % $(2)) * $(786432)) + (((r14_z / $(6144)) % $(128)) * $(6144)) + (r14_z % $(6144))), dtype=tl.float32) * tl.load($(vtanh_1_ptr) + ((((r14_z / $(786432)) % $(2)) * $(786432)) + (((r14_z / $(6144)) % $(128)) * $(6144)) + (r14_z % $(6144))), dtype=tl.float32)))
    r14_value = r14_value.to(tl.float32)
    r14_value = tl.broadcast_to(r14_value, [$(n)])
    tl.store($(vtanh_backward_ptr) + r14_z, r14_value)
  }

def stage14Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage14 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage14, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage15 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vtanh_backward_ptr : RegionName := if candidate then "candidate_vtanh_backward" else "vtanh_backward"
  let vdiv_2_ptr : RegionName := if candidate then "candidate_vdiv_2" else "vdiv_2"
  triton {
    r15_z = tl.arange($(n))
    r15_value = (tl.load($(vtanh_backward_ptr) + ((((r15_z / $(786432)) % $(2)) * $(786432)) + (((r15_z / $(6144)) % $(128)) * $(6144)) + (r15_z % $(6144))), dtype=tl.float32) / $((b : ℝ)))
    r15_value = r15_value.to(tl.float32)
    r15_value = tl.broadcast_to(r15_value, [$(n)])
    tl.store($(vdiv_2_ptr) + r15_z, r15_value)
  }

def stage15Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage15 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage15, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage16 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vmul_5_ptr : RegionName := if candidate then "candidate_vmul_5" else "vmul_5"
  let vmul_7_ptr : RegionName := if candidate then "candidate_vmul_7" else "vmul_7"
  triton {
    r16_z = tl.arange($(n))
    r16_value = (tl.load($(vmul_5_ptr) + ((((r16_z / $(786432)) % $(2)) * $(786432)) + (((r16_z / $(6144)) % $(128)) * $(6144)) + (r16_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_ptr) + ((((r16_z / $(786432)) % $(2)) * $(786432)) + (((r16_z / $(6144)) % $(128)) * $(6144)) + (r16_z % $(6144))), dtype=tl.float32))
    r16_value = r16_value.to(tl.float32)
    r16_value = tl.broadcast_to(r16_value, [$(n)])
    tl.store($(vmul_7_ptr) + r16_z, r16_value)
  }

def stage16Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage16 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage16, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage17 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vmul_5_ptr : RegionName := if candidate then "candidate_vmul_5" else "vmul_5"
  let vmul_8_ptr : RegionName := if candidate then "candidate_vmul_8" else "vmul_8"
  triton {
    r17_z = tl.arange($(n))
    r17_value = (tl.load($(vmul_5_ptr) + ((((r17_z / $(786432)) % $(2)) * $(786432)) + (((r17_z / $(6144)) % $(128)) * $(6144)) + (r17_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r17_z / $(786432)) % $(2)) * $(786432)) + (((r17_z / $(6144)) % $(128)) * $(6144)) + (r17_z % $(6144))), dtype=tl.float32))
    r17_value = r17_value.to(tl.float32)
    r17_value = tl.broadcast_to(r17_value, [$(n)])
    tl.store($(vmul_8_ptr) + r17_z, r17_value)
  }

def stage17Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage17 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage17, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage18 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vmul_7_ptr : RegionName := if candidate then "candidate_vmul_7" else "vmul_7"
  let vsigmoid_backward_ptr : RegionName := if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward"
  triton {
    r18_z = tl.arange($(n))
    r18_value = (tl.load($(vmul_7_ptr) + ((((r18_z / $(786432)) % $(2)) * $(786432)) + (((r18_z / $(6144)) % $(128)) * $(6144)) + (r18_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r18_z / $(786432)) % $(2)) * $(786432)) + (((r18_z / $(6144)) % $(128)) * $(6144)) + (r18_z % $(6144))), dtype=tl.float32) * ($(1) - tl.load($(vsigmoid_ptr) + ((((r18_z / $(786432)) % $(2)) * $(786432)) + (((r18_z / $(6144)) % $(128)) * $(6144)) + (r18_z % $(6144))), dtype=tl.float32)))
    r18_value = r18_value.to(tl.float32)
    r18_value = tl.broadcast_to(r18_value, [$(n)])
    tl.store($(vsigmoid_backward_ptr) + r18_z, r18_value)
  }

def stage18Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage18 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage18, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage19 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_8_ptr : RegionName := if candidate then "candidate_vmul_8" else "vmul_8"
  let vmul_9_ptr : RegionName := if candidate then "candidate_vmul_9" else "vmul_9"
  triton {
    r19_z = tl.arange($(n))
    r19_value = (tl.load($(vmul_8_ptr) + ((((r19_z / $(786432)) % $(2)) * $(786432)) + (((r19_z / $(6144)) % $(128)) * $(6144)) + (r19_z % $(6144))), dtype=tl.float32) * $((a : ℝ)))
    r19_value = r19_value.to(tl.float32)
    r19_value = tl.broadcast_to(r19_value, [$(n)])
    tl.store($(vmul_9_ptr) + r19_z, r19_value)
  }

def stage19Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage19 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage19, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage20 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vtanh_ptr : RegionName := if candidate then "candidate_vtanh" else "vtanh"
  let vmul_9_ptr : RegionName := if candidate then "candidate_vmul_9" else "vmul_9"
  let vtanh_backward_1_ptr : RegionName := if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1"
  triton {
    r20_z = tl.arange($(n))
    r20_value = (tl.load($(vmul_9_ptr) + ((((r20_z / $(786432)) % $(2)) * $(786432)) + (((r20_z / $(6144)) % $(128)) * $(6144)) + (r20_z % $(6144))), dtype=tl.float32) * ($(1) - tl.load($(vtanh_ptr) + ((((r20_z / $(786432)) % $(2)) * $(786432)) + (((r20_z / $(6144)) % $(128)) * $(6144)) + (r20_z % $(6144))), dtype=tl.float32) * tl.load($(vtanh_ptr) + ((((r20_z / $(786432)) % $(2)) * $(786432)) + (((r20_z / $(6144)) % $(128)) * $(6144)) + (r20_z % $(6144))), dtype=tl.float32)))
    r20_value = r20_value.to(tl.float32)
    r20_value = tl.broadcast_to(r20_value, [$(n)])
    tl.store($(vtanh_backward_1_ptr) + r20_z, r20_value)
  }

def stage20Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage20 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage20, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

-- `a`/`b` are used only inside `$((· : ℝ))` antiquotes, which the linter does not see.
set_option linter.unusedVariables false in
def stage21 (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vtanh_backward_1_ptr : RegionName := if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1"
  let vdiv_3_ptr : RegionName := if candidate then "candidate_vdiv_3" else "vdiv_3"
  triton {
    r21_z = tl.arange($(n))
    r21_value = (tl.load($(vtanh_backward_1_ptr) + ((((r21_z / $(786432)) % $(2)) * $(786432)) + (((r21_z / $(6144)) % $(128)) * $(6144)) + (r21_z % $(6144))), dtype=tl.float32) / $((a : ℝ)))
    r21_value = r21_value.to(tl.float32)
    r21_value = tl.broadcast_to(r21_value, [$(n)])
    tl.store($(vdiv_3_ptr) + r21_z, r21_value)
  }

def stage21Execution (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M ((stage21 a b) candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage21, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage22 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vsigmoid_backward_ptr : RegionName := if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward"
  let vdiv_3_ptr : RegionName := if candidate then "candidate_vdiv_3" else "vdiv_3"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  triton {
    r22_z = tl.arange($(n))
    r22_value = (tl.load($(vsigmoid_backward_ptr) + ((((r22_z / $(786432)) % $(2)) * $(786432)) + (((r22_z / $(6144)) % $(128)) * $(6144)) + (r22_z % $(6144))), dtype=tl.float32) + tl.load($(vdiv_3_ptr) + ((((r22_z / $(786432)) % $(2)) * $(786432)) + (((r22_z / $(6144)) % $(128)) * $(6144)) + (r22_z % $(6144))), dtype=tl.float32))
    r22_value = r22_value.to(tl.float32)
    r22_value = tl.broadcast_to(r22_value, [$(n)])
    tl.store($(vadd_ptr) + r22_z, r22_value)
  }

def stage22Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage22 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage22, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage23 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vdiv_2_ptr : RegionName := if candidate then "candidate_vdiv_2" else "vdiv_2"
  let vto_copy_4_ptr : RegionName := if candidate then "candidate_vto_copy_4" else "vto_copy_4"
  triton {
    r23_z = tl.arange($(n))
    r23_value = tl.load($(vdiv_2_ptr) + ((((r23_z / $(786432)) % $(2)) * $(786432)) + (((r23_z / $(6144)) % $(128)) * $(6144)) + (r23_z % $(6144))), dtype=tl.float32)
    r23_value = r23_value.to(tl.bfloat16)
    r23_value = tl.broadcast_to(r23_value, [$(n)])
    tl.store($(vto_copy_4_ptr) + r23_z, r23_value)
  }

def stage23Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage23 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage23, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage24 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  let vto_copy_5_ptr : RegionName := if candidate then "candidate_vto_copy_5" else "vto_copy_5"
  triton {
    r24_z = tl.arange($(n))
    r24_value = tl.load($(vadd_ptr) + ((((r24_z / $(786432)) % $(2)) * $(786432)) + (((r24_z / $(6144)) % $(128)) * $(6144)) + (r24_z % $(6144))), dtype=tl.float32)
    r24_value = r24_value.to(tl.bfloat16)
    r24_value = tl.broadcast_to(r24_value, [$(n)])
    tl.store($(vto_copy_5_ptr) + r24_z, r24_value)
  }

def stage24Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage24 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage24, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage25 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vto_copy_4_ptr : RegionName := if candidate then "candidate_vto_copy_4" else "vto_copy_4"
  let vto_copy_5_ptr : RegionName := if candidate then "candidate_vto_copy_5" else "vto_copy_5"
  let vcat_ptr : RegionName := if candidate then "candidate_vcat" else "vcat"
  triton {
    r25_z = tl.arange($(n))
    r25_value = tl.where((r25_z % $(12288)) < $(6144), tl.load($(vto_copy_5_ptr) + ((((r25_z / $(1572864)) % $(2)) * $(786432)) + (((r25_z / $(12288)) % $(128)) * $(6144)) + (((r25_z % $(12288)) - $(0)) % $(6144))), dtype=tl.bfloat16), tl.load($(vto_copy_4_ptr) + ((((r25_z / $(1572864)) % $(2)) * $(786432)) + (((r25_z / $(12288)) % $(128)) * $(6144)) + (((r25_z % $(12288)) - $(6144)) % $(6144))), dtype=tl.bfloat16))
    r25_value = r25_value.to(tl.bfloat16)
    r25_value = tl.broadcast_to(r25_value, [$(n)])
    tl.store($(vcat_ptr) + r25_z, r25_value)
  }

def stage25Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage25 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage25, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage26 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vcat_ptr : RegionName := if candidate then "candidate_vcat" else "vcat"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vcat_ptr) + ((((z / $(1572864)) % $(2)) * $(1572864)) + (((z / $(12288)) % $(128)) * $(12288)) + (z % $(12288))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def stage26Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage26 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage26, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

/-- Every complete source statement occurs in the decomposition. -/
theorem source_stages (a b : ℝ) (candidate : Bool) :
    ((source a b) candidate).surfaceBody =
      (stage0 candidate 1572864).surfaceBody ++ ((stage1 candidate 1572864).surfaceBody ++ (((stage2 a b) candidate 1572864).surfaceBody ++ ((stage3 candidate 1572864).surfaceBody ++ (((stage4 a b) candidate 1572864).surfaceBody ++ ((stage5 candidate 1572864).surfaceBody ++ ((stage6 candidate 1572864).surfaceBody ++ (((stage7 a b) candidate 1572864).surfaceBody ++ ((stage8 candidate 1572864).surfaceBody ++ (((stage9 a b) candidate 1572864).surfaceBody ++ ((stage10 candidate 1572864).surfaceBody ++ ((stage11 candidate 1572864).surfaceBody ++ ((stage12 candidate 1572864).surfaceBody ++ (((stage13 a b) candidate 1572864).surfaceBody ++ ((stage14 candidate 1572864).surfaceBody ++ (((stage15 a b) candidate 1572864).surfaceBody ++ ((stage16 candidate 1572864).surfaceBody ++ ((stage17 candidate 1572864).surfaceBody ++ ((stage18 candidate 1572864).surfaceBody ++ (((stage19 a b) candidate 1572864).surfaceBody ++ ((stage20 candidate 1572864).surfaceBody ++ (((stage21 a b) candidate 1572864).surfaceBody ++ ((stage22 candidate 1572864).surfaceBody ++ ((stage23 candidate 1572864).surfaceBody ++ ((stage24 candidate 1572864).surfaceBody ++ ((stage25 candidate 3145728).surfaceBody ++ ((stage26 candidate 3145728).surfaceBody)))))))))))))))))))))))))) := by rfl

theorem read_bound_0_0 (n : Nat) (bounded : n ≤ 1572864) (i : Fin n) : ((((i.val / 786432) % 2) * 1572864) + (((i.val / 6144) % 128) * 12288) + (i.val % 6144)) < 3145728 := by
  have hi := i.isLt
  omega

theorem read_bound_1_0 (n : Nat) (bounded : n ≤ 1572864) (i : Fin n) : ((((i.val / 786432) % 2) * 1572864) + (((i.val / 6144) % 128) * 12288) + (i.val % 6144) + 6144) < 3145728 := by
  have hi := i.isLt
  omega

/-- Every half-width (`[2,128,6144]`) read index stays inside its
`1572864`-element region; shared by all stages 2–24. -/
theorem read_bound_half (n : Nat) (bounded : n ≤ 1572864) (i : Fin n) : ((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144)) < 1572864 := by
  have hi := i.isLt
  omega

theorem read_bound_25_0 (n : Nat) (bounded : n ≤ 3145728) (i : Fin n) : ((((i.val / 1572864) % 2) * 786432) + (((i.val / 12288) % 128) * 6144) + (((i.val % 12288) - 0) % 6144)) < 1572864 := by
  have hi := i.isLt
  omega

theorem read_bound_25_1 (n : Nat) (bounded : n ≤ 3145728) (i : Fin n) : ((((i.val / 1572864) % 2) * 786432) + (((i.val / 12288) % 128) * 6144) + (((i.val % 12288) - 6144) % 6144)) < 1572864 := by
  have hi := i.isLt
  omega

theorem read_bound_26_0 (n : Nat) (bounded : n ≤ 3145728) (i : Fin n) : ((((i.val / 1572864) % 2) * 1572864) + (((i.val / 12288) % 128) * 12288) + (i.val % 12288)) < 3145728 := by
  have hi := i.isLt
  omega

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ n ≤ offset) :
    (stage0Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ n ≤ offset) :
    (stage1Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage2_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ n ≤ offset) :
    ((stage2Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage3_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vtanh" else "vtanh") ∨ n ≤ offset) :
    (stage3Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage4_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    ((stage4Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage5_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ n ≤ offset) :
    (stage5Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage6_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ n ≤ offset) :
    (stage6Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage6Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage7_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv_1" else "vdiv_1") ∨ n ≤ offset) :
    ((stage7Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage7Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage8_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vtanh_1" else "vtanh_1") ∨ n ≤ offset) :
    (stage8Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage8Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage9_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_2" else "vmul_2") ∨ n ≤ offset) :
    ((stage9Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage9Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage10_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_3" else "vto_copy_3") ∨ n ≤ offset) :
    (stage10Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage10Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage11_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_4" else "vmul_4") ∨ n ≤ offset) :
    (stage11Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage11Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage12_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_5" else "vmul_5") ∨ n ≤ offset) :
    (stage12Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage12Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage13_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_6" else "vmul_6") ∨ n ≤ offset) :
    ((stage13Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage13Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage14_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vtanh_backward" else "vtanh_backward") ∨ n ≤ offset) :
    (stage14Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage14Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage15_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv_2" else "vdiv_2") ∨ n ≤ offset) :
    ((stage15Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage15Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage16_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_7" else "vmul_7") ∨ n ≤ offset) :
    (stage16Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage16Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage17_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_8" else "vmul_8") ∨ n ≤ offset) :
    (stage17Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage17Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage18_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward") ∨ n ≤ offset) :
    (stage18Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage18Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage19_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_9" else "vmul_9") ∨ n ≤ offset) :
    ((stage19Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage19Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage20_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1") ∨ n ≤ offset) :
    (stage20Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage20Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage21_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv_3" else "vdiv_3") ∨ n ≤ offset) :
    ((stage21Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage21Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage22_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ n ≤ offset) :
    (stage22Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage22Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage23_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_4" else "vto_copy_4") ∨ n ≤ offset) :
    (stage23Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage23Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage24_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_5" else "vto_copy_5") ∨ n ≤ offset) :
    (stage24Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage24Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage25_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vcat" else "vcat") ∨ n ≤ offset) :
    (stage25Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage25Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage26_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage26Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage26Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 3145728, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin n) :
    (stage0Execution M Bool.false n left).val.mem "vto_copy" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vto_copy" i.val := by
  have r0 : left.mem "input0" (((((i.val / 786432) % 2) * 1572864) + (((i.val / 6144) % 128) * 12288) + (i.val % 6144))) = right.mem "input0" (((((i.val / 786432) % 2) * 1572864) + (((i.val / 6144) % 128) * 12288) + (i.val % 6144))) := h0 ⟨_, read_bound_0_0 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy" _ _ i.val i.isLt, dense_at n "candidate_vto_copy" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 3145728, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin n) :
    (stage1Execution M Bool.false n left).val.mem "vto_copy_1" i.val =
      (stage1Execution M Bool.true n right).val.mem "candidate_vto_copy_1" i.val := by
  have r0 : left.mem "input0" (((((i.val / 786432) % 2) * 1572864) + (((i.val / 6144) % 128) * 12288) + (i.val % 6144) + 6144)) = right.mem "input0" (((((i.val / 786432) % 2) * 1572864) + (((i.val / 6144) % 128) * 12288) + (i.val % 6144) + 6144)) := h0 ⟨_, read_bound_1_0 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_1" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage2_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    ((stage2Execution a b) M Bool.false n left).val.mem "vdiv" i.val =
      ((stage2Execution a b) M Bool.true n right).val.mem "candidate_vdiv" i.val := by
  have r0 : left.mem "vto_copy" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vto_copy" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv" _ _ i.val i.isLt, dense_at n "candidate_vdiv" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage3_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vdiv" i.val = right.mem "candidate_vdiv" i.val) (i : Fin n) :
    (stage3Execution M Bool.false n left).val.mem "vtanh" i.val =
      (stage3Execution M Bool.true n right).val.mem "candidate_vtanh" i.val := by
  have r0 : left.mem "vdiv" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vdiv" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vtanh" _ _ i.val i.isLt, dense_at n "candidate_vtanh" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage4_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh" i.val = right.mem "candidate_vtanh" i.val) (i : Fin n) :
    ((stage4Execution a b) M Bool.false n left).val.mem "vmul" i.val =
      ((stage4Execution a b) M Bool.true n right).val.mem "candidate_vmul" i.val := by
  have r0 : left.mem "vtanh" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vtanh" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul" _ _ i.val i.isLt, dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage5_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    (stage5Execution M Bool.false n left).val.mem "vsigmoid" i.val =
      (stage5Execution M Bool.true n right).val.mem "candidate_vsigmoid" i.val := by
  have r0 : left.mem "vto_copy" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vto_copy" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsigmoid" _ _ i.val i.isLt, dense_at n "candidate_vsigmoid" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage6_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin n) :
    (stage6Execution M Bool.false n left).val.mem "vmul_1" i.val =
      (stage6Execution M Bool.true n right).val.mem "candidate_vmul_1" i.val := by
  have r0 : left.mem "vmul" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vsigmoid" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vsigmoid" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage6Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_1" _ _ i.val i.isLt, dense_at n "candidate_vmul_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage7_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_1" i.val = right.mem "candidate_vto_copy_1" i.val) (i : Fin n) :
    ((stage7Execution a b) M Bool.false n left).val.mem "vdiv_1" i.val =
      ((stage7Execution a b) M Bool.true n right).val.mem "candidate_vdiv_1" i.val := by
  have r0 : left.mem "vto_copy_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vto_copy_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage7Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv_1" _ _ i.val i.isLt, dense_at n "candidate_vdiv_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage8_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vdiv_1" i.val = right.mem "candidate_vdiv_1" i.val) (i : Fin n) :
    (stage8Execution M Bool.false n left).val.mem "vtanh_1" i.val =
      (stage8Execution M Bool.true n right).val.mem "candidate_vtanh_1" i.val := by
  have r0 : left.mem "vdiv_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vdiv_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage8Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vtanh_1" _ _ i.val i.isLt, dense_at n "candidate_vtanh_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage9_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh_1" i.val = right.mem "candidate_vtanh_1" i.val) (i : Fin n) :
    ((stage9Execution a b) M Bool.false n left).val.mem "vmul_2" i.val =
      ((stage9Execution a b) M Bool.true n right).val.mem "candidate_vmul_2" i.val := by
  have r0 : left.mem "vtanh_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vtanh_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage9Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_2" _ _ i.val i.isLt, dense_at n "candidate_vmul_2" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage10_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "input1" i.val = right.mem "input1" i.val) (i : Fin n) :
    (stage10Execution M Bool.false n left).val.mem "vto_copy_3" i.val =
      (stage10Execution M Bool.true n right).val.mem "candidate_vto_copy_3" i.val := by
  have r0 : left.mem "input1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "input1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage10Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_3" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_3" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage11_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_3" i.val = right.mem "candidate_vto_copy_3" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vmul_1" i.val = right.mem "candidate_vmul_1" i.val) (i : Fin n) :
    (stage11Execution M Bool.false n left).val.mem "vmul_4" i.val =
      (stage11Execution M Bool.true n right).val.mem "candidate_vmul_4" i.val := by
  have r0 : left.mem "vto_copy_3" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vto_copy_3" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vmul_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage11Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_4" _ _ i.val i.isLt, dense_at n "candidate_vmul_4" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage12_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_3" i.val = right.mem "candidate_vto_copy_3" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vmul_2" i.val = right.mem "candidate_vmul_2" i.val) (i : Fin n) :
    (stage12Execution M Bool.false n left).val.mem "vmul_5" i.val =
      (stage12Execution M Bool.true n right).val.mem "candidate_vmul_5" i.val := by
  have r0 : left.mem "vto_copy_3" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vto_copy_3" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vmul_2" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_2" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage12Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_5" _ _ i.val i.isLt, dense_at n "candidate_vmul_5" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage13_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_4" i.val = right.mem "candidate_vmul_4" i.val) (i : Fin n) :
    ((stage13Execution a b) M Bool.false n left).val.mem "vmul_6" i.val =
      ((stage13Execution a b) M Bool.true n right).val.mem "candidate_vmul_6" i.val := by
  have r0 : left.mem "vmul_4" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_4" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage13Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_6" _ _ i.val i.isLt, dense_at n "candidate_vmul_6" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage14_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_6" i.val = right.mem "candidate_vmul_6" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vtanh_1" i.val = right.mem "candidate_vtanh_1" i.val) (i : Fin n) :
    (stage14Execution M Bool.false n left).val.mem "vtanh_backward" i.val =
      (stage14Execution M Bool.true n right).val.mem "candidate_vtanh_backward" i.val := by
  have r0 : left.mem "vmul_6" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_6" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vtanh_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vtanh_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage14Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vtanh_backward" _ _ i.val i.isLt, dense_at n "candidate_vtanh_backward" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage15_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh_backward" i.val = right.mem "candidate_vtanh_backward" i.val) (i : Fin n) :
    ((stage15Execution a b) M Bool.false n left).val.mem "vdiv_2" i.val =
      ((stage15Execution a b) M Bool.true n right).val.mem "candidate_vdiv_2" i.val := by
  have r0 : left.mem "vtanh_backward" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vtanh_backward" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage15Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv_2" _ _ i.val i.isLt, dense_at n "candidate_vdiv_2" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage16_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_5" i.val = right.mem "candidate_vmul_5" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin n) :
    (stage16Execution M Bool.false n left).val.mem "vmul_7" i.val =
      (stage16Execution M Bool.true n right).val.mem "candidate_vmul_7" i.val := by
  have r0 : left.mem "vmul_5" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_5" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vmul" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage16Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_7" _ _ i.val i.isLt, dense_at n "candidate_vmul_7" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage17_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_5" i.val = right.mem "candidate_vmul_5" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin n) :
    (stage17Execution M Bool.false n left).val.mem "vmul_8" i.val =
      (stage17Execution M Bool.true n right).val.mem "candidate_vmul_8" i.val := by
  have r0 : left.mem "vmul_5" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_5" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vsigmoid" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vsigmoid" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage17Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_8" _ _ i.val i.isLt, dense_at n "candidate_vmul_8" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage18_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_7" i.val = right.mem "candidate_vmul_7" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin n) :
    (stage18Execution M Bool.false n left).val.mem "vsigmoid_backward" i.val =
      (stage18Execution M Bool.true n right).val.mem "candidate_vsigmoid_backward" i.val := by
  have r0 : left.mem "vmul_7" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_7" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vsigmoid" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vsigmoid" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage18Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsigmoid_backward" _ _ i.val i.isLt, dense_at n "candidate_vsigmoid_backward" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage19_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_8" i.val = right.mem "candidate_vmul_8" i.val) (i : Fin n) :
    ((stage19Execution a b) M Bool.false n left).val.mem "vmul_9" i.val =
      ((stage19Execution a b) M Bool.true n right).val.mem "candidate_vmul_9" i.val := by
  have r0 : left.mem "vmul_8" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_8" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage19Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_9" _ _ i.val i.isLt, dense_at n "candidate_vmul_9" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage20_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_9" i.val = right.mem "candidate_vmul_9" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vtanh" i.val = right.mem "candidate_vtanh" i.val) (i : Fin n) :
    (stage20Execution M Bool.false n left).val.mem "vtanh_backward_1" i.val =
      (stage20Execution M Bool.true n right).val.mem "candidate_vtanh_backward_1" i.val := by
  have r0 : left.mem "vmul_9" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vmul_9" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vtanh" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vtanh" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage20Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vtanh_backward_1" _ _ i.val i.isLt, dense_at n "candidate_vtanh_backward_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage21_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh_backward_1" i.val = right.mem "candidate_vtanh_backward_1" i.val) (i : Fin n) :
    ((stage21Execution a b) M Bool.false n left).val.mem "vdiv_3" i.val =
      ((stage21Execution a b) M Bool.true n right).val.mem "candidate_vdiv_3" i.val := by
  have r0 : left.mem "vtanh_backward_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vtanh_backward_1" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage21Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv_3" _ _ i.val i.isLt, dense_at n "candidate_vdiv_3" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage22_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vsigmoid_backward" i.val = right.mem "candidate_vsigmoid_backward" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vdiv_3" i.val = right.mem "candidate_vdiv_3" i.val) (i : Fin n) :
    (stage22Execution M Bool.false n left).val.mem "vadd" i.val =
      (stage22Execution M Bool.true n right).val.mem "candidate_vadd" i.val := by
  have r0 : left.mem "vsigmoid_backward" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vsigmoid_backward" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  have r1 : left.mem "vdiv_3" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vdiv_3" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h1 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage22Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vadd" _ _ i.val i.isLt, dense_at n "candidate_vadd" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage23_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vdiv_2" i.val = right.mem "candidate_vdiv_2" i.val) (i : Fin n) :
    (stage23Execution M Bool.false n left).val.mem "vto_copy_4" i.val =
      (stage23Execution M Bool.true n right).val.mem "candidate_vto_copy_4" i.val := by
  have r0 : left.mem "vdiv_2" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vdiv_2" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage23Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_4" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_4" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage24_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin n) :
    (stage24Execution M Bool.false n left).val.mem "vto_copy_5" i.val =
      (stage24Execution M Bool.true n right).val.mem "candidate_vto_copy_5" i.val := by
  have r0 : left.mem "vadd" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) = right.mem "candidate_vadd" (((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144))) := h0 ⟨_, read_bound_half n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage24Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_5" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_5" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage25_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 3145728)
    (left right : State α)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_5" i.val = right.mem "candidate_vto_copy_5" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vto_copy_4" i.val = right.mem "candidate_vto_copy_4" i.val) (i : Fin n) :
    (stage25Execution M Bool.false n left).val.mem "vcat" i.val =
      (stage25Execution M Bool.true n right).val.mem "candidate_vcat" i.val := by
  have r0 : left.mem "vto_copy_5" (((((i.val / 1572864) % 2) * 786432) + (((i.val / 12288) % 128) * 6144) + (((i.val % 12288) - 0) % 6144))) = right.mem "candidate_vto_copy_5" (((((i.val / 1572864) % 2) * 786432) + (((i.val / 12288) % 128) * 6144) + (((i.val % 12288) - 0) % 6144))) := h0 ⟨_, read_bound_25_0 n bounded i⟩
  have r1 : left.mem "vto_copy_4" (((((i.val / 1572864) % 2) * 786432) + (((i.val / 12288) % 128) * 6144) + (((i.val % 12288) - 6144) % 6144))) = right.mem "candidate_vto_copy_4" (((((i.val / 1572864) % 2) * 786432) + (((i.val / 12288) % 128) * 6144) + (((i.val % 12288) - 6144) % 6144))) := h1 ⟨_, read_bound_25_1 n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage25Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vcat" _ _ i.val i.isLt, dense_at n "candidate_vcat" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage26_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 3145728)
    (left right : State α)
    (h0 : ∀ i : Fin 3145728, left.mem "vcat" i.val = right.mem "candidate_vcat" i.val) (i : Fin n) :
    (stage26Execution M Bool.false n left).val.mem "out" i.val =
      (stage26Execution M Bool.true n right).val.mem "out" i.val := by
  have r0 : left.mem "vcat" (((((i.val / 1572864) % 2) * 1572864) + (((i.val / 12288) % 128) * 12288) + (i.val % 12288))) = right.mem "candidate_vcat" (((((i.val / 1572864) % 2) * 1572864) + (((i.val / 12288) % 128) * 12288) + (i.val % 12288))) := h0 ⟨_, read_bound_26_0 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage26Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

structure Trace (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  s3 : State α
  s4 : State α
  s5 : State α
  s6 : State α
  s7 : State α
  s8 : State α
  s9 : State α
  s10 : State α
  s11 : State α
  s12 : State α
  s13 : State α
  s14 : State α
  s15 : State α
  s16 : State α
  s17 : State α
  s18 : State α
  s19 : State α
  s20 : State α
  s21 : State α
  s22 : State α
  s23 : State α
  s24 : State α
  s25 : State α
  s26 : State α
  h0 : run M (stage0 candidate 1572864).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 1572864).surfaceBody s0 = some s1
  h2 : run M ((stage2 a b) candidate 1572864).surfaceBody s1 = some s2
  h3 : run M (stage3 candidate 1572864).surfaceBody s2 = some s3
  h4 : run M ((stage4 a b) candidate 1572864).surfaceBody s3 = some s4
  h5 : run M (stage5 candidate 1572864).surfaceBody s4 = some s5
  h6 : run M (stage6 candidate 1572864).surfaceBody s5 = some s6
  h7 : run M ((stage7 a b) candidate 1572864).surfaceBody s6 = some s7
  h8 : run M (stage8 candidate 1572864).surfaceBody s7 = some s8
  h9 : run M ((stage9 a b) candidate 1572864).surfaceBody s8 = some s9
  h10 : run M (stage10 candidate 1572864).surfaceBody s9 = some s10
  h11 : run M (stage11 candidate 1572864).surfaceBody s10 = some s11
  h12 : run M (stage12 candidate 1572864).surfaceBody s11 = some s12
  h13 : run M ((stage13 a b) candidate 1572864).surfaceBody s12 = some s13
  h14 : run M (stage14 candidate 1572864).surfaceBody s13 = some s14
  h15 : run M ((stage15 a b) candidate 1572864).surfaceBody s14 = some s15
  h16 : run M (stage16 candidate 1572864).surfaceBody s15 = some s16
  h17 : run M (stage17 candidate 1572864).surfaceBody s16 = some s17
  h18 : run M (stage18 candidate 1572864).surfaceBody s17 = some s18
  h19 : run M ((stage19 a b) candidate 1572864).surfaceBody s18 = some s19
  h20 : run M (stage20 candidate 1572864).surfaceBody s19 = some s20
  h21 : run M ((stage21 a b) candidate 1572864).surfaceBody s20 = some s21
  h22 : run M (stage22 candidate 1572864).surfaceBody s21 = some s22
  h23 : run M (stage23 candidate 1572864).surfaceBody s22 = some s23
  h24 : run M (stage24 candidate 1572864).surfaceBody s23 = some s24
  h25 : run M (stage25 candidate 3145728).surfaceBody s24 = some s25
  h26 : run M (stage26 candidate 3145728).surfaceBody s25 = some s26

def trace (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) : (Trace a b) M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 1572864 initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 1572864 s0
  obtain ⟨s2,h2⟩ := (stage2Execution a b) M candidate 1572864 s1
  obtain ⟨s3,h3⟩ := stage3Execution M candidate 1572864 s2
  obtain ⟨s4,h4⟩ := (stage4Execution a b) M candidate 1572864 s3
  obtain ⟨s5,h5⟩ := stage5Execution M candidate 1572864 s4
  obtain ⟨s6,h6⟩ := stage6Execution M candidate 1572864 s5
  obtain ⟨s7,h7⟩ := (stage7Execution a b) M candidate 1572864 s6
  obtain ⟨s8,h8⟩ := stage8Execution M candidate 1572864 s7
  obtain ⟨s9,h9⟩ := (stage9Execution a b) M candidate 1572864 s8
  obtain ⟨s10,h10⟩ := stage10Execution M candidate 1572864 s9
  obtain ⟨s11,h11⟩ := stage11Execution M candidate 1572864 s10
  obtain ⟨s12,h12⟩ := stage12Execution M candidate 1572864 s11
  obtain ⟨s13,h13⟩ := (stage13Execution a b) M candidate 1572864 s12
  obtain ⟨s14,h14⟩ := stage14Execution M candidate 1572864 s13
  obtain ⟨s15,h15⟩ := (stage15Execution a b) M candidate 1572864 s14
  obtain ⟨s16,h16⟩ := stage16Execution M candidate 1572864 s15
  obtain ⟨s17,h17⟩ := stage17Execution M candidate 1572864 s16
  obtain ⟨s18,h18⟩ := stage18Execution M candidate 1572864 s17
  obtain ⟨s19,h19⟩ := (stage19Execution a b) M candidate 1572864 s18
  obtain ⟨s20,h20⟩ := stage20Execution M candidate 1572864 s19
  obtain ⟨s21,h21⟩ := (stage21Execution a b) M candidate 1572864 s20
  obtain ⟨s22,h22⟩ := stage22Execution M candidate 1572864 s21
  obtain ⟨s23,h23⟩ := stage23Execution M candidate 1572864 s22
  obtain ⟨s24,h24⟩ := stage24Execution M candidate 1572864 s23
  obtain ⟨s25,h25⟩ := stage25Execution M candidate 3145728 s24
  obtain ⟨s26,h26⟩ := stage26Execution M candidate 3145728 s25
  exact ⟨s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15,s16,s17,s18,s19,s20,s21,s22,s23,s24,s25,s26,h0,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10,h11,h12,h13,h14,h15,h16,h17,h18,h19,h20,h21,h22,h23,h24,h25,h26⟩

theorem trace_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : (Trace a b) M candidate initial) :
    run M ((source a b) candidate).surfaceBody initial = some t.s26 := by
  rw [(source_stages a b)]
  rw [run_append, t.h0]
  simp only [Option.bind_some]
  rw [run_append, t.h1]
  simp only [Option.bind_some]
  rw [run_append, t.h2]
  simp only [Option.bind_some]
  rw [run_append, t.h3]
  simp only [Option.bind_some]
  rw [run_append, t.h4]
  simp only [Option.bind_some]
  rw [run_append, t.h5]
  simp only [Option.bind_some]
  rw [run_append, t.h6]
  simp only [Option.bind_some]
  rw [run_append, t.h7]
  simp only [Option.bind_some]
  rw [run_append, t.h8]
  simp only [Option.bind_some]
  rw [run_append, t.h9]
  simp only [Option.bind_some]
  rw [run_append, t.h10]
  simp only [Option.bind_some]
  rw [run_append, t.h11]
  simp only [Option.bind_some]
  rw [run_append, t.h12]
  simp only [Option.bind_some]
  rw [run_append, t.h13]
  simp only [Option.bind_some]
  rw [run_append, t.h14]
  simp only [Option.bind_some]
  rw [run_append, t.h15]
  simp only [Option.bind_some]
  rw [run_append, t.h16]
  simp only [Option.bind_some]
  rw [run_append, t.h17]
  simp only [Option.bind_some]
  rw [run_append, t.h18]
  simp only [Option.bind_some]
  rw [run_append, t.h19]
  simp only [Option.bind_some]
  rw [run_append, t.h20]
  simp only [Option.bind_some]
  rw [run_append, t.h21]
  simp only [Option.bind_some]
  rw [run_append, t.h22]
  simp only [Option.bind_some]
  rw [run_append, t.h23]
  simp only [Option.bind_some]
  rw [run_append, t.h24]
  simp only [Option.bind_some]
  rw [run_append, t.h25]
  simp only [Option.bind_some]
  exact t.h26

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage0 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage0Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage0_frame M candidate 1572864 s q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 3145728, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin 1572864) :
    lout.mem "vto_copy" i.val = rout.mem "candidate_vto_copy" i.val := by
  have el : lout = (stage0Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false 1572864 left).property)
  have er : rout = (stage0Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage0_same M 1572864 (by decide) left right h0 i

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage1 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage1Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage1_frame M candidate 1572864 s q offset outside

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 3145728, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin 1572864) :
    lout.mem "vto_copy_1" i.val = rout.mem "candidate_vto_copy_1" i.val := by
  have el : lout = (stage1Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false 1572864 left).property)
  have er : rout = (stage1Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage1_same M 1572864 (by decide) left right h0 i

theorem stage2_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage2 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage2Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage2Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage2_frame a b) M candidate 1572864 s q offset outside

theorem stage2_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage2 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage2 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin 1572864) :
    lout.mem "vdiv" i.val = rout.mem "candidate_vdiv" i.val := by
  have el : lout = ((stage2Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage2Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage2Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage2Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage2_same a b) M 1572864 (by decide) left right h0 i

theorem stage3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage3 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vtanh" else "vtanh") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage3Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage3Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage3_frame M candidate 1572864 s q offset outside

theorem stage3_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage3 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage3 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vdiv" i.val = right.mem "candidate_vdiv" i.val) (i : Fin 1572864) :
    lout.mem "vtanh" i.val = rout.mem "candidate_vtanh" i.val := by
  have el : lout = (stage3Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage3Execution M Bool.false 1572864 left).property)
  have er : rout = (stage3Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage3Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage3_same M 1572864 (by decide) left right h0 i

theorem stage4_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage4 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage4Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage4Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage4_frame a b) M candidate 1572864 s q offset outside

theorem stage4_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage4 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage4 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh" i.val = right.mem "candidate_vtanh" i.val) (i : Fin 1572864) :
    lout.mem "vmul" i.val = rout.mem "candidate_vmul" i.val := by
  have el : lout = ((stage4Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage4Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage4Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage4Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage4_same a b) M 1572864 (by decide) left right h0 i

theorem stage5_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage5 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage5Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage5Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage5_frame M candidate 1572864 s q offset outside

theorem stage5_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage5 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage5 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin 1572864) :
    lout.mem "vsigmoid" i.val = rout.mem "candidate_vsigmoid" i.val := by
  have el : lout = (stage5Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage5Execution M Bool.false 1572864 left).property)
  have er : rout = (stage5Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage5Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage5_same M 1572864 (by decide) left right h0 i

theorem stage6_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage6 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage6Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage6Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage6_frame M candidate 1572864 s q offset outside

theorem stage6_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage6 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage6 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin 1572864) :
    lout.mem "vmul_1" i.val = rout.mem "candidate_vmul_1" i.val := by
  have el : lout = (stage6Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage6Execution M Bool.false 1572864 left).property)
  have er : rout = (stage6Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage6Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage6_same M 1572864 (by decide) left right h0 h1 i

theorem stage7_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage7 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv_1" else "vdiv_1") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage7Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage7Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage7_frame a b) M candidate 1572864 s q offset outside

theorem stage7_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage7 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage7 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_1" i.val = right.mem "candidate_vto_copy_1" i.val) (i : Fin 1572864) :
    lout.mem "vdiv_1" i.val = rout.mem "candidate_vdiv_1" i.val := by
  have el : lout = ((stage7Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage7Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage7Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage7Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage7_same a b) M 1572864 (by decide) left right h0 i

theorem stage8_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage8 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vtanh_1" else "vtanh_1") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage8Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage8Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage8_frame M candidate 1572864 s q offset outside

theorem stage8_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage8 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage8 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vdiv_1" i.val = right.mem "candidate_vdiv_1" i.val) (i : Fin 1572864) :
    lout.mem "vtanh_1" i.val = rout.mem "candidate_vtanh_1" i.val := by
  have el : lout = (stage8Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage8Execution M Bool.false 1572864 left).property)
  have er : rout = (stage8Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage8Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage8_same M 1572864 (by decide) left right h0 i

theorem stage9_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage9 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_2" else "vmul_2") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage9Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage9Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage9_frame a b) M candidate 1572864 s q offset outside

theorem stage9_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage9 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage9 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh_1" i.val = right.mem "candidate_vtanh_1" i.val) (i : Fin 1572864) :
    lout.mem "vmul_2" i.val = rout.mem "candidate_vmul_2" i.val := by
  have el : lout = ((stage9Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage9Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage9Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage9Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage9_same a b) M 1572864 (by decide) left right h0 i

theorem stage10_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage10 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_3" else "vto_copy_3") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage10Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage10Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage10_frame M candidate 1572864 s q offset outside

theorem stage10_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage10 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage10 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "input1" i.val = right.mem "input1" i.val) (i : Fin 1572864) :
    lout.mem "vto_copy_3" i.val = rout.mem "candidate_vto_copy_3" i.val := by
  have el : lout = (stage10Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage10Execution M Bool.false 1572864 left).property)
  have er : rout = (stage10Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage10Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage10_same M 1572864 (by decide) left right h0 i

theorem stage11_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage11 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_4" else "vmul_4") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage11Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage11Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage11_frame M candidate 1572864 s q offset outside

theorem stage11_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage11 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage11 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_3" i.val = right.mem "candidate_vto_copy_3" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vmul_1" i.val = right.mem "candidate_vmul_1" i.val) (i : Fin 1572864) :
    lout.mem "vmul_4" i.val = rout.mem "candidate_vmul_4" i.val := by
  have el : lout = (stage11Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage11Execution M Bool.false 1572864 left).property)
  have er : rout = (stage11Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage11Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage11_same M 1572864 (by decide) left right h0 h1 i

theorem stage12_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage12 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_5" else "vmul_5") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage12Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage12Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage12_frame M candidate 1572864 s q offset outside

theorem stage12_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage12 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage12 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_3" i.val = right.mem "candidate_vto_copy_3" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vmul_2" i.val = right.mem "candidate_vmul_2" i.val) (i : Fin 1572864) :
    lout.mem "vmul_5" i.val = rout.mem "candidate_vmul_5" i.val := by
  have el : lout = (stage12Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage12Execution M Bool.false 1572864 left).property)
  have er : rout = (stage12Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage12Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage12_same M 1572864 (by decide) left right h0 h1 i

theorem stage13_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage13 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_6" else "vmul_6") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage13Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage13Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage13_frame a b) M candidate 1572864 s q offset outside

theorem stage13_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage13 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage13 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_4" i.val = right.mem "candidate_vmul_4" i.val) (i : Fin 1572864) :
    lout.mem "vmul_6" i.val = rout.mem "candidate_vmul_6" i.val := by
  have el : lout = ((stage13Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage13Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage13Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage13Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage13_same a b) M 1572864 (by decide) left right h0 i

theorem stage14_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage14 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vtanh_backward" else "vtanh_backward") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage14Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage14Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage14_frame M candidate 1572864 s q offset outside

theorem stage14_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage14 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage14 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_6" i.val = right.mem "candidate_vmul_6" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vtanh_1" i.val = right.mem "candidate_vtanh_1" i.val) (i : Fin 1572864) :
    lout.mem "vtanh_backward" i.val = rout.mem "candidate_vtanh_backward" i.val := by
  have el : lout = (stage14Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage14Execution M Bool.false 1572864 left).property)
  have er : rout = (stage14Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage14Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage14_same M 1572864 (by decide) left right h0 h1 i

theorem stage15_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage15 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv_2" else "vdiv_2") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage15Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage15Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage15_frame a b) M candidate 1572864 s q offset outside

theorem stage15_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage15 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage15 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh_backward" i.val = right.mem "candidate_vtanh_backward" i.val) (i : Fin 1572864) :
    lout.mem "vdiv_2" i.val = rout.mem "candidate_vdiv_2" i.val := by
  have el : lout = ((stage15Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage15Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage15Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage15Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage15_same a b) M 1572864 (by decide) left right h0 i

theorem stage16_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage16 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_7" else "vmul_7") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage16Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage16Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage16_frame M candidate 1572864 s q offset outside

theorem stage16_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage16 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage16 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_5" i.val = right.mem "candidate_vmul_5" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin 1572864) :
    lout.mem "vmul_7" i.val = rout.mem "candidate_vmul_7" i.val := by
  have el : lout = (stage16Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage16Execution M Bool.false 1572864 left).property)
  have er : rout = (stage16Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage16Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage16_same M 1572864 (by decide) left right h0 h1 i

theorem stage17_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage17 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_8" else "vmul_8") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage17Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage17Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage17_frame M candidate 1572864 s q offset outside

theorem stage17_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage17 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage17 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_5" i.val = right.mem "candidate_vmul_5" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin 1572864) :
    lout.mem "vmul_8" i.val = rout.mem "candidate_vmul_8" i.val := by
  have el : lout = (stage17Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage17Execution M Bool.false 1572864 left).property)
  have er : rout = (stage17Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage17Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage17_same M 1572864 (by decide) left right h0 h1 i

theorem stage18_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage18 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage18Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage18Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage18_frame M candidate 1572864 s q offset outside

theorem stage18_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage18 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage18 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_7" i.val = right.mem "candidate_vmul_7" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin 1572864) :
    lout.mem "vsigmoid_backward" i.val = rout.mem "candidate_vsigmoid_backward" i.val := by
  have el : lout = (stage18Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage18Execution M Bool.false 1572864 left).property)
  have er : rout = (stage18Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage18Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage18_same M 1572864 (by decide) left right h0 h1 i

theorem stage19_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage19 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_9" else "vmul_9") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage19Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage19Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage19_frame a b) M candidate 1572864 s q offset outside

theorem stage19_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage19 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage19 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_8" i.val = right.mem "candidate_vmul_8" i.val) (i : Fin 1572864) :
    lout.mem "vmul_9" i.val = rout.mem "candidate_vmul_9" i.val := by
  have el : lout = ((stage19Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage19Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage19Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage19Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage19_same a b) M 1572864 (by decide) left right h0 i

theorem stage20_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage20 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage20Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage20Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage20_frame M candidate 1572864 s q offset outside

theorem stage20_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage20 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage20 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vmul_9" i.val = right.mem "candidate_vmul_9" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vtanh" i.val = right.mem "candidate_vtanh" i.val) (i : Fin 1572864) :
    lout.mem "vtanh_backward_1" i.val = rout.mem "candidate_vtanh_backward_1" i.val := by
  have el : lout = (stage20Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage20Execution M Bool.false 1572864 left).property)
  have er : rout = (stage20Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage20Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage20_same M 1572864 (by decide) left right h0 h1 i

theorem stage21_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M ((stage21 a b) candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv_3" else "vdiv_3") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage21Execution a b) M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans ((stage21Execution a b) M candidate 1572864 s).property)
  rw [eq]
  exact (stage21_frame a b) M candidate 1572864 s q offset outside

theorem stage21_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M ((stage21 a b) Bool.false 1572864).surfaceBody left = some lout)
    (re : run M ((stage21 a b) Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vtanh_backward_1" i.val = right.mem "candidate_vtanh_backward_1" i.val) (i : Fin 1572864) :
    lout.mem "vdiv_3" i.val = rout.mem "candidate_vdiv_3" i.val := by
  have el : lout = ((stage21Execution a b) M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans ((stage21Execution a b) M Bool.false 1572864 left).property)
  have er : rout = ((stage21Execution a b) M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans ((stage21Execution a b) M Bool.true 1572864 right).property)
  rw [el,er]
  exact (stage21_same a b) M 1572864 (by decide) left right h0 i

theorem stage22_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage22 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage22Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage22Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage22_frame M candidate 1572864 s q offset outside

theorem stage22_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage22 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage22 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vsigmoid_backward" i.val = right.mem "candidate_vsigmoid_backward" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vdiv_3" i.val = right.mem "candidate_vdiv_3" i.val) (i : Fin 1572864) :
    lout.mem "vadd" i.val = rout.mem "candidate_vadd" i.val := by
  have el : lout = (stage22Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage22Execution M Bool.false 1572864 left).property)
  have er : rout = (stage22Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage22Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage22_same M 1572864 (by decide) left right h0 h1 i

theorem stage23_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage23 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_4" else "vto_copy_4") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage23Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage23Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage23_frame M candidate 1572864 s q offset outside

theorem stage23_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage23 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage23 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vdiv_2" i.val = right.mem "candidate_vdiv_2" i.val) (i : Fin 1572864) :
    lout.mem "vto_copy_4" i.val = rout.mem "candidate_vto_copy_4" i.val := by
  have el : lout = (stage23Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage23Execution M Bool.false 1572864 left).property)
  have er : rout = (stage23Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage23Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage23_same M 1572864 (by decide) left right h0 i

theorem stage24_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage24 candidate 1572864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_5" else "vto_copy_5") ∨ 1572864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage24Execution M candidate 1572864 s).val :=
    Option.some.inj (executed.symm.trans (stage24Execution M candidate 1572864 s).property)
  rw [eq]
  exact stage24_frame M candidate 1572864 s q offset outside

theorem stage24_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage24 Bool.false 1572864).surfaceBody left = some lout)
    (re : run M (stage24 Bool.true 1572864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin 1572864) :
    lout.mem "vto_copy_5" i.val = rout.mem "candidate_vto_copy_5" i.val := by
  have el : lout = (stage24Execution M Bool.false 1572864 left).val :=
    Option.some.inj (le.symm.trans (stage24Execution M Bool.false 1572864 left).property)
  have er : rout = (stage24Execution M Bool.true 1572864 right).val :=
    Option.some.inj (re.symm.trans (stage24Execution M Bool.true 1572864 right).property)
  rw [el,er]
  exact stage24_same M 1572864 (by decide) left right h0 i

theorem stage25_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage25 candidate 3145728).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vcat" else "vcat") ∨ 3145728 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage25Execution M candidate 3145728 s).val :=
    Option.some.inj (executed.symm.trans (stage25Execution M candidate 3145728 s).property)
  rw [eq]
  exact stage25_frame M candidate 3145728 s q offset outside

theorem stage25_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage25 Bool.false 3145728).surfaceBody left = some lout)
    (re : run M (stage25 Bool.true 3145728).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 1572864, left.mem "vto_copy_5" i.val = right.mem "candidate_vto_copy_5" i.val)
    (h1 : ∀ i : Fin 1572864, left.mem "vto_copy_4" i.val = right.mem "candidate_vto_copy_4" i.val) (i : Fin 3145728) :
    lout.mem "vcat" i.val = rout.mem "candidate_vcat" i.val := by
  have el : lout = (stage25Execution M Bool.false 3145728 left).val :=
    Option.some.inj (le.symm.trans (stage25Execution M Bool.false 3145728 left).property)
  have er : rout = (stage25Execution M Bool.true 3145728 right).val :=
    Option.some.inj (re.symm.trans (stage25Execution M Bool.true 3145728 right).property)
  rw [el,er]
  exact stage25_same M 3145728 (by decide) left right h0 h1 i

theorem stage26_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage26 candidate 3145728).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ 3145728 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage26Execution M candidate 3145728 s).val :=
    Option.some.inj (executed.symm.trans (stage26Execution M candidate 3145728 s).property)
  rw [eq]
  exact stage26_frame M candidate 3145728 s q offset outside

theorem stage26_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage26 Bool.false 3145728).surfaceBody left = some lout)
    (re : run M (stage26 Bool.true 3145728).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 3145728, left.mem "vcat" i.val = right.mem "candidate_vcat" i.val) (i : Fin 3145728) :
    lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage26Execution M Bool.false 3145728 left).val :=
    Option.some.inj (le.symm.trans (stage26Execution M Bool.false 3145728 left).property)
  have er : rout = (stage26Execution M Bool.true 3145728 right).val :=
    Option.some.inj (re.symm.trans (stage26Execution M Bool.true 3145728 right).property)
  rw [el,er]
  exact stage26_same M 3145728 (by decide) left right h0 i

theorem trace_same_output (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (initial : State α) (left : (Trace a b) M Bool.false initial) (right : (Trace a b) M Bool.true initial) (i : Fin 3145728) :
    left.s26.mem "out" i.val = right.s26.mem "out" i.val := by
  have d0_0 : ∀ k : Fin 3145728, initial.mem "input0" k.val = initial.mem "input0" k.val := by
    intro k
    try rfl
  have v0 : ∀ k : Fin 1572864, left.s0.mem "vto_copy" k.val = right.s0.mem "candidate_vto_copy" k.val := by
    intro k
    exact stage0_same_run M initial initial left.s0 right.s0 left.h0 right.h0 d0_0 k
  have d1_0 : ∀ k : Fin 3145728, left.s0.mem "input0" k.val = right.s0.mem "input0" k.val := by
    intro k
    rw [stage0_frame_run M Bool.false initial left.s0 left.h0 "input0" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.true initial right.s0 right.h0 "input0" k.val (Or.inl (by decide))]
    try rfl
  have v1 : ∀ k : Fin 1572864, left.s1.mem "vto_copy_1" k.val = right.s1.mem "candidate_vto_copy_1" k.val := by
    intro k
    exact stage1_same_run M left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 d1_0 k
  have d2_0 : ∀ k : Fin 1572864, left.s1.mem "vto_copy" k.val = right.s1.mem "candidate_vto_copy" k.val := by
    intro k
    rw [stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "vto_copy" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "candidate_vto_copy" k.val (Or.inl (by decide))]
    exact v0 k
  have v2 : ∀ k : Fin 1572864, left.s2.mem "vdiv" k.val = right.s2.mem "candidate_vdiv" k.val := by
    intro k
    exact (stage2_same_run a b) M left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 d2_0 k
  have d3_0 : ∀ k : Fin 1572864, left.s2.mem "vdiv" k.val = right.s2.mem "candidate_vdiv" k.val := by
    intro k
    exact v2 k
  have v3 : ∀ k : Fin 1572864, left.s3.mem "vtanh" k.val = right.s3.mem "candidate_vtanh" k.val := by
    intro k
    exact stage3_same_run M left.s2 right.s2 left.s3 right.s3 left.h3 right.h3 d3_0 k
  have d4_0 : ∀ k : Fin 1572864, left.s3.mem "vtanh" k.val = right.s3.mem "candidate_vtanh" k.val := by
    intro k
    exact v3 k
  have v4 : ∀ k : Fin 1572864, left.s4.mem "vmul" k.val = right.s4.mem "candidate_vmul" k.val := by
    intro k
    exact (stage4_same_run a b) M left.s3 right.s3 left.s4 right.s4 left.h4 right.h4 d4_0 k
  have d5_0 : ∀ k : Fin 1572864, left.s4.mem "vto_copy" k.val = right.s4.mem "candidate_vto_copy" k.val := by
    intro k
    rw [(stage4_frame_run a b) M Bool.false left.s3 left.s4 left.h4 "vto_copy" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.true right.s3 right.s4 right.h4 "candidate_vto_copy" k.val (Or.inl (by decide)),
      stage3_frame_run M Bool.false left.s2 left.s3 left.h3 "vto_copy" k.val (Or.inl (by decide)),
      stage3_frame_run M Bool.true right.s2 right.s3 right.h3 "candidate_vto_copy" k.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.false left.s1 left.s2 left.h2 "vto_copy" k.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.true right.s1 right.s2 right.h2 "candidate_vto_copy" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "vto_copy" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "candidate_vto_copy" k.val (Or.inl (by decide))]
    exact v0 k
  have v5 : ∀ k : Fin 1572864, left.s5.mem "vsigmoid" k.val = right.s5.mem "candidate_vsigmoid" k.val := by
    intro k
    exact stage5_same_run M left.s4 right.s4 left.s5 right.s5 left.h5 right.h5 d5_0 k
  have d6_0 : ∀ k : Fin 1572864, left.s5.mem "vmul" k.val = right.s5.mem "candidate_vmul" k.val := by
    intro k
    rw [stage5_frame_run M Bool.false left.s4 left.s5 left.h5 "vmul" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true right.s4 right.s5 right.h5 "candidate_vmul" k.val (Or.inl (by decide))]
    exact v4 k
  have d6_1 : ∀ k : Fin 1572864, left.s5.mem "vsigmoid" k.val = right.s5.mem "candidate_vsigmoid" k.val := by
    intro k
    exact v5 k
  have v6 : ∀ k : Fin 1572864, left.s6.mem "vmul_1" k.val = right.s6.mem "candidate_vmul_1" k.val := by
    intro k
    exact stage6_same_run M left.s5 right.s5 left.s6 right.s6 left.h6 right.h6 d6_0 d6_1 k
  have d7_0 : ∀ k : Fin 1572864, left.s6.mem "vto_copy_1" k.val = right.s6.mem "candidate_vto_copy_1" k.val := by
    intro k
    rw [stage6_frame_run M Bool.false left.s5 left.s6 left.h6 "vto_copy_1" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true right.s5 right.s6 right.h6 "candidate_vto_copy_1" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.false left.s4 left.s5 left.h5 "vto_copy_1" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true right.s4 right.s5 right.h5 "candidate_vto_copy_1" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.false left.s3 left.s4 left.h4 "vto_copy_1" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.true right.s3 right.s4 right.h4 "candidate_vto_copy_1" k.val (Or.inl (by decide)),
      stage3_frame_run M Bool.false left.s2 left.s3 left.h3 "vto_copy_1" k.val (Or.inl (by decide)),
      stage3_frame_run M Bool.true right.s2 right.s3 right.h3 "candidate_vto_copy_1" k.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.false left.s1 left.s2 left.h2 "vto_copy_1" k.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.true right.s1 right.s2 right.h2 "candidate_vto_copy_1" k.val (Or.inl (by decide))]
    exact v1 k
  have v7 : ∀ k : Fin 1572864, left.s7.mem "vdiv_1" k.val = right.s7.mem "candidate_vdiv_1" k.val := by
    intro k
    exact (stage7_same_run a b) M left.s6 right.s6 left.s7 right.s7 left.h7 right.h7 d7_0 k
  have d8_0 : ∀ k : Fin 1572864, left.s7.mem "vdiv_1" k.val = right.s7.mem "candidate_vdiv_1" k.val := by
    intro k
    exact v7 k
  have v8 : ∀ k : Fin 1572864, left.s8.mem "vtanh_1" k.val = right.s8.mem "candidate_vtanh_1" k.val := by
    intro k
    exact stage8_same_run M left.s7 right.s7 left.s8 right.s8 left.h8 right.h8 d8_0 k
  have d9_0 : ∀ k : Fin 1572864, left.s8.mem "vtanh_1" k.val = right.s8.mem "candidate_vtanh_1" k.val := by
    intro k
    exact v8 k
  have v9 : ∀ k : Fin 1572864, left.s9.mem "vmul_2" k.val = right.s9.mem "candidate_vmul_2" k.val := by
    intro k
    exact (stage9_same_run a b) M left.s8 right.s8 left.s9 right.s9 left.h9 right.h9 d9_0 k
  have d10_0 : ∀ k : Fin 1572864, left.s9.mem "input1" k.val = right.s9.mem "input1" k.val := by
    intro k
    rw [(stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "input1" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "input1" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false left.s7 left.s8 left.h8 "input1" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true right.s7 right.s8 right.h8 "input1" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false left.s6 left.s7 left.h7 "input1" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true right.s6 right.s7 right.h7 "input1" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.false left.s5 left.s6 left.h6 "input1" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true right.s5 right.s6 right.h6 "input1" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.false left.s4 left.s5 left.h5 "input1" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true right.s4 right.s5 right.h5 "input1" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.false left.s3 left.s4 left.h4 "input1" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.true right.s3 right.s4 right.h4 "input1" k.val (Or.inl (by decide)),
      stage3_frame_run M Bool.false left.s2 left.s3 left.h3 "input1" k.val (Or.inl (by decide)),
      stage3_frame_run M Bool.true right.s2 right.s3 right.h3 "input1" k.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.false left.s1 left.s2 left.h2 "input1" k.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.true right.s1 right.s2 right.h2 "input1" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "input1" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "input1" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.false initial left.s0 left.h0 "input1" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.true initial right.s0 right.h0 "input1" k.val (Or.inl (by decide))]
    try rfl
  have v10 : ∀ k : Fin 1572864, left.s10.mem "vto_copy_3" k.val = right.s10.mem "candidate_vto_copy_3" k.val := by
    intro k
    exact stage10_same_run M left.s9 right.s9 left.s10 right.s10 left.h10 right.h10 d10_0 k
  have d11_0 : ∀ k : Fin 1572864, left.s10.mem "vto_copy_3" k.val = right.s10.mem "candidate_vto_copy_3" k.val := by
    intro k
    exact v10 k
  have d11_1 : ∀ k : Fin 1572864, left.s10.mem "vmul_1" k.val = right.s10.mem "candidate_vmul_1" k.val := by
    intro k
    rw [stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vmul_1" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vmul_1" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "vmul_1" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "candidate_vmul_1" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false left.s7 left.s8 left.h8 "vmul_1" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true right.s7 right.s8 right.h8 "candidate_vmul_1" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false left.s6 left.s7 left.h7 "vmul_1" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true right.s6 right.s7 right.h7 "candidate_vmul_1" k.val (Or.inl (by decide))]
    exact v6 k
  have v11 : ∀ k : Fin 1572864, left.s11.mem "vmul_4" k.val = right.s11.mem "candidate_vmul_4" k.val := by
    intro k
    exact stage11_same_run M left.s10 right.s10 left.s11 right.s11 left.h11 right.h11 d11_0 d11_1 k
  have d12_0 : ∀ k : Fin 1572864, left.s11.mem "vto_copy_3" k.val = right.s11.mem "candidate_vto_copy_3" k.val := by
    intro k
    rw [stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vto_copy_3" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vto_copy_3" k.val (Or.inl (by decide))]
    exact v10 k
  have d12_1 : ∀ k : Fin 1572864, left.s11.mem "vmul_2" k.val = right.s11.mem "candidate_vmul_2" k.val := by
    intro k
    rw [stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vmul_2" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vmul_2" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vmul_2" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vmul_2" k.val (Or.inl (by decide))]
    exact v9 k
  have v12 : ∀ k : Fin 1572864, left.s12.mem "vmul_5" k.val = right.s12.mem "candidate_vmul_5" k.val := by
    intro k
    exact stage12_same_run M left.s11 right.s11 left.s12 right.s12 left.h12 right.h12 d12_0 d12_1 k
  have d13_0 : ∀ k : Fin 1572864, left.s12.mem "vmul_4" k.val = right.s12.mem "candidate_vmul_4" k.val := by
    intro k
    rw [stage12_frame_run M Bool.false left.s11 left.s12 left.h12 "vmul_4" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.true right.s11 right.s12 right.h12 "candidate_vmul_4" k.val (Or.inl (by decide))]
    exact v11 k
  have v13 : ∀ k : Fin 1572864, left.s13.mem "vmul_6" k.val = right.s13.mem "candidate_vmul_6" k.val := by
    intro k
    exact (stage13_same_run a b) M left.s12 right.s12 left.s13 right.s13 left.h13 right.h13 d13_0 k
  have d14_0 : ∀ k : Fin 1572864, left.s13.mem "vmul_6" k.val = right.s13.mem "candidate_vmul_6" k.val := by
    intro k
    exact v13 k
  have d14_1 : ∀ k : Fin 1572864, left.s13.mem "vtanh_1" k.val = right.s13.mem "candidate_vtanh_1" k.val := by
    intro k
    rw [(stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vtanh_1" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vtanh_1" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.false left.s11 left.s12 left.h12 "vtanh_1" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.true right.s11 right.s12 right.h12 "candidate_vtanh_1" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vtanh_1" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vtanh_1" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vtanh_1" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vtanh_1" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "vtanh_1" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "candidate_vtanh_1" k.val (Or.inl (by decide))]
    exact v8 k
  have v14 : ∀ k : Fin 1572864, left.s14.mem "vtanh_backward" k.val = right.s14.mem "candidate_vtanh_backward" k.val := by
    intro k
    exact stage14_same_run M left.s13 right.s13 left.s14 right.s14 left.h14 right.h14 d14_0 d14_1 k
  have d15_0 : ∀ k : Fin 1572864, left.s14.mem "vtanh_backward" k.val = right.s14.mem "candidate_vtanh_backward" k.val := by
    intro k
    exact v14 k
  have v15 : ∀ k : Fin 1572864, left.s15.mem "vdiv_2" k.val = right.s15.mem "candidate_vdiv_2" k.val := by
    intro k
    exact (stage15_same_run a b) M left.s14 right.s14 left.s15 right.s15 left.h15 right.h15 d15_0 k
  have d16_0 : ∀ k : Fin 1572864, left.s15.mem "vmul_5" k.val = right.s15.mem "candidate_vmul_5" k.val := by
    intro k
    rw [(stage15_frame_run a b) M Bool.false left.s14 left.s15 left.h15 "vmul_5" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.true right.s14 right.s15 right.h15 "candidate_vmul_5" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.false left.s13 left.s14 left.h14 "vmul_5" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.true right.s13 right.s14 right.h14 "candidate_vmul_5" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vmul_5" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vmul_5" k.val (Or.inl (by decide))]
    exact v12 k
  have d16_1 : ∀ k : Fin 1572864, left.s15.mem "vmul" k.val = right.s15.mem "candidate_vmul" k.val := by
    intro k
    rw [(stage15_frame_run a b) M Bool.false left.s14 left.s15 left.h15 "vmul" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.true right.s14 right.s15 right.h15 "candidate_vmul" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.false left.s13 left.s14 left.h14 "vmul" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.true right.s13 right.s14 right.h14 "candidate_vmul" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vmul" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vmul" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.false left.s11 left.s12 left.h12 "vmul" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.true right.s11 right.s12 right.h12 "candidate_vmul" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vmul" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vmul" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vmul" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vmul" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "vmul" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "candidate_vmul" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false left.s7 left.s8 left.h8 "vmul" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true right.s7 right.s8 right.h8 "candidate_vmul" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false left.s6 left.s7 left.h7 "vmul" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true right.s6 right.s7 right.h7 "candidate_vmul" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.false left.s5 left.s6 left.h6 "vmul" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true right.s5 right.s6 right.h6 "candidate_vmul" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.false left.s4 left.s5 left.h5 "vmul" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true right.s4 right.s5 right.h5 "candidate_vmul" k.val (Or.inl (by decide))]
    exact v4 k
  have v16 : ∀ k : Fin 1572864, left.s16.mem "vmul_7" k.val = right.s16.mem "candidate_vmul_7" k.val := by
    intro k
    exact stage16_same_run M left.s15 right.s15 left.s16 right.s16 left.h16 right.h16 d16_0 d16_1 k
  have d17_0 : ∀ k : Fin 1572864, left.s16.mem "vmul_5" k.val = right.s16.mem "candidate_vmul_5" k.val := by
    intro k
    rw [stage16_frame_run M Bool.false left.s15 left.s16 left.h16 "vmul_5" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.true right.s15 right.s16 right.h16 "candidate_vmul_5" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.false left.s14 left.s15 left.h15 "vmul_5" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.true right.s14 right.s15 right.h15 "candidate_vmul_5" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.false left.s13 left.s14 left.h14 "vmul_5" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.true right.s13 right.s14 right.h14 "candidate_vmul_5" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vmul_5" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vmul_5" k.val (Or.inl (by decide))]
    exact v12 k
  have d17_1 : ∀ k : Fin 1572864, left.s16.mem "vsigmoid" k.val = right.s16.mem "candidate_vsigmoid" k.val := by
    intro k
    rw [stage16_frame_run M Bool.false left.s15 left.s16 left.h16 "vsigmoid" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.true right.s15 right.s16 right.h16 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.false left.s14 left.s15 left.h15 "vsigmoid" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.true right.s14 right.s15 right.h15 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.false left.s13 left.s14 left.h14 "vsigmoid" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.true right.s13 right.s14 right.h14 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vsigmoid" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.false left.s11 left.s12 left.h12 "vsigmoid" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.true right.s11 right.s12 right.h12 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vsigmoid" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vsigmoid" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "vsigmoid" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false left.s7 left.s8 left.h8 "vsigmoid" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true right.s7 right.s8 right.h8 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false left.s6 left.s7 left.h7 "vsigmoid" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true right.s6 right.s7 right.h7 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.false left.s5 left.s6 left.h6 "vsigmoid" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true right.s5 right.s6 right.h6 "candidate_vsigmoid" k.val (Or.inl (by decide))]
    exact v5 k
  have v17 : ∀ k : Fin 1572864, left.s17.mem "vmul_8" k.val = right.s17.mem "candidate_vmul_8" k.val := by
    intro k
    exact stage17_same_run M left.s16 right.s16 left.s17 right.s17 left.h17 right.h17 d17_0 d17_1 k
  have d18_0 : ∀ k : Fin 1572864, left.s17.mem "vmul_7" k.val = right.s17.mem "candidate_vmul_7" k.val := by
    intro k
    rw [stage17_frame_run M Bool.false left.s16 left.s17 left.h17 "vmul_7" k.val (Or.inl (by decide)),
      stage17_frame_run M Bool.true right.s16 right.s17 right.h17 "candidate_vmul_7" k.val (Or.inl (by decide))]
    exact v16 k
  have d18_1 : ∀ k : Fin 1572864, left.s17.mem "vsigmoid" k.val = right.s17.mem "candidate_vsigmoid" k.val := by
    intro k
    rw [stage17_frame_run M Bool.false left.s16 left.s17 left.h17 "vsigmoid" k.val (Or.inl (by decide)),
      stage17_frame_run M Bool.true right.s16 right.s17 right.h17 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.false left.s15 left.s16 left.h16 "vsigmoid" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.true right.s15 right.s16 right.h16 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.false left.s14 left.s15 left.h15 "vsigmoid" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.true right.s14 right.s15 right.h15 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.false left.s13 left.s14 left.h14 "vsigmoid" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.true right.s13 right.s14 right.h14 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vsigmoid" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.false left.s11 left.s12 left.h12 "vsigmoid" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.true right.s11 right.s12 right.h12 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vsigmoid" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vsigmoid" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "vsigmoid" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false left.s7 left.s8 left.h8 "vsigmoid" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true right.s7 right.s8 right.h8 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false left.s6 left.s7 left.h7 "vsigmoid" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true right.s6 right.s7 right.h7 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.false left.s5 left.s6 left.h6 "vsigmoid" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true right.s5 right.s6 right.h6 "candidate_vsigmoid" k.val (Or.inl (by decide))]
    exact v5 k
  have v18 : ∀ k : Fin 1572864, left.s18.mem "vsigmoid_backward" k.val = right.s18.mem "candidate_vsigmoid_backward" k.val := by
    intro k
    exact stage18_same_run M left.s17 right.s17 left.s18 right.s18 left.h18 right.h18 d18_0 d18_1 k
  have d19_0 : ∀ k : Fin 1572864, left.s18.mem "vmul_8" k.val = right.s18.mem "candidate_vmul_8" k.val := by
    intro k
    rw [stage18_frame_run M Bool.false left.s17 left.s18 left.h18 "vmul_8" k.val (Or.inl (by decide)),
      stage18_frame_run M Bool.true right.s17 right.s18 right.h18 "candidate_vmul_8" k.val (Or.inl (by decide))]
    exact v17 k
  have v19 : ∀ k : Fin 1572864, left.s19.mem "vmul_9" k.val = right.s19.mem "candidate_vmul_9" k.val := by
    intro k
    exact (stage19_same_run a b) M left.s18 right.s18 left.s19 right.s19 left.h19 right.h19 d19_0 k
  have d20_0 : ∀ k : Fin 1572864, left.s19.mem "vmul_9" k.val = right.s19.mem "candidate_vmul_9" k.val := by
    intro k
    exact v19 k
  have d20_1 : ∀ k : Fin 1572864, left.s19.mem "vtanh" k.val = right.s19.mem "candidate_vtanh" k.val := by
    intro k
    rw [(stage19_frame_run a b) M Bool.false left.s18 left.s19 left.h19 "vtanh" k.val (Or.inl (by decide)),
      (stage19_frame_run a b) M Bool.true right.s18 right.s19 right.h19 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage18_frame_run M Bool.false left.s17 left.s18 left.h18 "vtanh" k.val (Or.inl (by decide)),
      stage18_frame_run M Bool.true right.s17 right.s18 right.h18 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage17_frame_run M Bool.false left.s16 left.s17 left.h17 "vtanh" k.val (Or.inl (by decide)),
      stage17_frame_run M Bool.true right.s16 right.s17 right.h17 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.false left.s15 left.s16 left.h16 "vtanh" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.true right.s15 right.s16 right.h16 "candidate_vtanh" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.false left.s14 left.s15 left.h15 "vtanh" k.val (Or.inl (by decide)),
      (stage15_frame_run a b) M Bool.true right.s14 right.s15 right.h15 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.false left.s13 left.s14 left.h14 "vtanh" k.val (Or.inl (by decide)),
      stage14_frame_run M Bool.true right.s13 right.s14 right.h14 "candidate_vtanh" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.false left.s12 left.s13 left.h13 "vtanh" k.val (Or.inl (by decide)),
      (stage13_frame_run a b) M Bool.true right.s12 right.s13 right.h13 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.false left.s11 left.s12 left.h12 "vtanh" k.val (Or.inl (by decide)),
      stage12_frame_run M Bool.true right.s11 right.s12 right.h12 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.false left.s10 left.s11 left.h11 "vtanh" k.val (Or.inl (by decide)),
      stage11_frame_run M Bool.true right.s10 right.s11 right.h11 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.false left.s9 left.s10 left.h10 "vtanh" k.val (Or.inl (by decide)),
      stage10_frame_run M Bool.true right.s9 right.s10 right.h10 "candidate_vtanh" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.false left.s8 left.s9 left.h9 "vtanh" k.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true right.s8 right.s9 right.h9 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false left.s7 left.s8 left.h8 "vtanh" k.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true right.s7 right.s8 right.h8 "candidate_vtanh" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false left.s6 left.s7 left.h7 "vtanh" k.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true right.s6 right.s7 right.h7 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.false left.s5 left.s6 left.h6 "vtanh" k.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true right.s5 right.s6 right.h6 "candidate_vtanh" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.false left.s4 left.s5 left.h5 "vtanh" k.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true right.s4 right.s5 right.h5 "candidate_vtanh" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.false left.s3 left.s4 left.h4 "vtanh" k.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.true right.s3 right.s4 right.h4 "candidate_vtanh" k.val (Or.inl (by decide))]
    exact v3 k
  have v20 : ∀ k : Fin 1572864, left.s20.mem "vtanh_backward_1" k.val = right.s20.mem "candidate_vtanh_backward_1" k.val := by
    intro k
    exact stage20_same_run M left.s19 right.s19 left.s20 right.s20 left.h20 right.h20 d20_0 d20_1 k
  have d21_0 : ∀ k : Fin 1572864, left.s20.mem "vtanh_backward_1" k.val = right.s20.mem "candidate_vtanh_backward_1" k.val := by
    intro k
    exact v20 k
  have v21 : ∀ k : Fin 1572864, left.s21.mem "vdiv_3" k.val = right.s21.mem "candidate_vdiv_3" k.val := by
    intro k
    exact (stage21_same_run a b) M left.s20 right.s20 left.s21 right.s21 left.h21 right.h21 d21_0 k
  have d22_0 : ∀ k : Fin 1572864, left.s21.mem "vsigmoid_backward" k.val = right.s21.mem "candidate_vsigmoid_backward" k.val := by
    intro k
    rw [(stage21_frame_run a b) M Bool.false left.s20 left.s21 left.h21 "vsigmoid_backward" k.val (Or.inl (by decide)),
      (stage21_frame_run a b) M Bool.true right.s20 right.s21 right.h21 "candidate_vsigmoid_backward" k.val (Or.inl (by decide)),
      stage20_frame_run M Bool.false left.s19 left.s20 left.h20 "vsigmoid_backward" k.val (Or.inl (by decide)),
      stage20_frame_run M Bool.true right.s19 right.s20 right.h20 "candidate_vsigmoid_backward" k.val (Or.inl (by decide)),
      (stage19_frame_run a b) M Bool.false left.s18 left.s19 left.h19 "vsigmoid_backward" k.val (Or.inl (by decide)),
      (stage19_frame_run a b) M Bool.true right.s18 right.s19 right.h19 "candidate_vsigmoid_backward" k.val (Or.inl (by decide))]
    exact v18 k
  have d22_1 : ∀ k : Fin 1572864, left.s21.mem "vdiv_3" k.val = right.s21.mem "candidate_vdiv_3" k.val := by
    intro k
    exact v21 k
  have v22 : ∀ k : Fin 1572864, left.s22.mem "vadd" k.val = right.s22.mem "candidate_vadd" k.val := by
    intro k
    exact stage22_same_run M left.s21 right.s21 left.s22 right.s22 left.h22 right.h22 d22_0 d22_1 k
  have d23_0 : ∀ k : Fin 1572864, left.s22.mem "vdiv_2" k.val = right.s22.mem "candidate_vdiv_2" k.val := by
    intro k
    rw [stage22_frame_run M Bool.false left.s21 left.s22 left.h22 "vdiv_2" k.val (Or.inl (by decide)),
      stage22_frame_run M Bool.true right.s21 right.s22 right.h22 "candidate_vdiv_2" k.val (Or.inl (by decide)),
      (stage21_frame_run a b) M Bool.false left.s20 left.s21 left.h21 "vdiv_2" k.val (Or.inl (by decide)),
      (stage21_frame_run a b) M Bool.true right.s20 right.s21 right.h21 "candidate_vdiv_2" k.val (Or.inl (by decide)),
      stage20_frame_run M Bool.false left.s19 left.s20 left.h20 "vdiv_2" k.val (Or.inl (by decide)),
      stage20_frame_run M Bool.true right.s19 right.s20 right.h20 "candidate_vdiv_2" k.val (Or.inl (by decide)),
      (stage19_frame_run a b) M Bool.false left.s18 left.s19 left.h19 "vdiv_2" k.val (Or.inl (by decide)),
      (stage19_frame_run a b) M Bool.true right.s18 right.s19 right.h19 "candidate_vdiv_2" k.val (Or.inl (by decide)),
      stage18_frame_run M Bool.false left.s17 left.s18 left.h18 "vdiv_2" k.val (Or.inl (by decide)),
      stage18_frame_run M Bool.true right.s17 right.s18 right.h18 "candidate_vdiv_2" k.val (Or.inl (by decide)),
      stage17_frame_run M Bool.false left.s16 left.s17 left.h17 "vdiv_2" k.val (Or.inl (by decide)),
      stage17_frame_run M Bool.true right.s16 right.s17 right.h17 "candidate_vdiv_2" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.false left.s15 left.s16 left.h16 "vdiv_2" k.val (Or.inl (by decide)),
      stage16_frame_run M Bool.true right.s15 right.s16 right.h16 "candidate_vdiv_2" k.val (Or.inl (by decide))]
    exact v15 k
  have v23 : ∀ k : Fin 1572864, left.s23.mem "vto_copy_4" k.val = right.s23.mem "candidate_vto_copy_4" k.val := by
    intro k
    exact stage23_same_run M left.s22 right.s22 left.s23 right.s23 left.h23 right.h23 d23_0 k
  have d24_0 : ∀ k : Fin 1572864, left.s23.mem "vadd" k.val = right.s23.mem "candidate_vadd" k.val := by
    intro k
    rw [stage23_frame_run M Bool.false left.s22 left.s23 left.h23 "vadd" k.val (Or.inl (by decide)),
      stage23_frame_run M Bool.true right.s22 right.s23 right.h23 "candidate_vadd" k.val (Or.inl (by decide))]
    exact v22 k
  have v24 : ∀ k : Fin 1572864, left.s24.mem "vto_copy_5" k.val = right.s24.mem "candidate_vto_copy_5" k.val := by
    intro k
    exact stage24_same_run M left.s23 right.s23 left.s24 right.s24 left.h24 right.h24 d24_0 k
  have d25_0 : ∀ k : Fin 1572864, left.s24.mem "vto_copy_5" k.val = right.s24.mem "candidate_vto_copy_5" k.val := by
    intro k
    exact v24 k
  have d25_1 : ∀ k : Fin 1572864, left.s24.mem "vto_copy_4" k.val = right.s24.mem "candidate_vto_copy_4" k.val := by
    intro k
    rw [stage24_frame_run M Bool.false left.s23 left.s24 left.h24 "vto_copy_4" k.val (Or.inl (by decide)),
      stage24_frame_run M Bool.true right.s23 right.s24 right.h24 "candidate_vto_copy_4" k.val (Or.inl (by decide))]
    exact v23 k
  have v25 : ∀ k : Fin 3145728, left.s25.mem "vcat" k.val = right.s25.mem "candidate_vcat" k.val := by
    intro k
    exact stage25_same_run M left.s24 right.s24 left.s25 right.s25 left.h25 right.h25 d25_0 d25_1 k
  have d26_0 : ∀ k : Fin 3145728, left.s25.mem "vcat" k.val = right.s25.mem "candidate_vcat" k.val := by
    intro k
    exact v25 k
  have v26 : ∀ k : Fin 3145728, left.s26.mem "out" k.val = right.s26.mem "out" k.val := by
    intro k
    exact stage26_same_run M left.s25 right.s25 left.s26 right.s26 left.h26 right.h26 d26_0 k
  exact v26 i

theorem trace_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : (Trace a b) M candidate initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ 1572864 ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ 1572864 ≤ offset)
    (h2 : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ 1572864 ≤ offset)
    (h3 : q ≠ (if candidate then "candidate_vtanh" else "vtanh") ∨ 1572864 ≤ offset)
    (h4 : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 1572864 ≤ offset)
    (h5 : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ 1572864 ≤ offset)
    (h6 : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ 1572864 ≤ offset)
    (h7 : q ≠ (if candidate then "candidate_vdiv_1" else "vdiv_1") ∨ 1572864 ≤ offset)
    (h8 : q ≠ (if candidate then "candidate_vtanh_1" else "vtanh_1") ∨ 1572864 ≤ offset)
    (h9 : q ≠ (if candidate then "candidate_vmul_2" else "vmul_2") ∨ 1572864 ≤ offset)
    (h10 : q ≠ (if candidate then "candidate_vto_copy_3" else "vto_copy_3") ∨ 1572864 ≤ offset)
    (h11 : q ≠ (if candidate then "candidate_vmul_4" else "vmul_4") ∨ 1572864 ≤ offset)
    (h12 : q ≠ (if candidate then "candidate_vmul_5" else "vmul_5") ∨ 1572864 ≤ offset)
    (h13 : q ≠ (if candidate then "candidate_vmul_6" else "vmul_6") ∨ 1572864 ≤ offset)
    (h14 : q ≠ (if candidate then "candidate_vtanh_backward" else "vtanh_backward") ∨ 1572864 ≤ offset)
    (h15 : q ≠ (if candidate then "candidate_vdiv_2" else "vdiv_2") ∨ 1572864 ≤ offset)
    (h16 : q ≠ (if candidate then "candidate_vmul_7" else "vmul_7") ∨ 1572864 ≤ offset)
    (h17 : q ≠ (if candidate then "candidate_vmul_8" else "vmul_8") ∨ 1572864 ≤ offset)
    (h18 : q ≠ (if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward") ∨ 1572864 ≤ offset)
    (h19 : q ≠ (if candidate then "candidate_vmul_9" else "vmul_9") ∨ 1572864 ≤ offset)
    (h20 : q ≠ (if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1") ∨ 1572864 ≤ offset)
    (h21 : q ≠ (if candidate then "candidate_vdiv_3" else "vdiv_3") ∨ 1572864 ≤ offset)
    (h22 : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 1572864 ≤ offset)
    (h23 : q ≠ (if candidate then "candidate_vto_copy_4" else "vto_copy_4") ∨ 1572864 ≤ offset)
    (h24 : q ≠ (if candidate then "candidate_vto_copy_5" else "vto_copy_5") ∨ 1572864 ≤ offset)
    (h25 : q ≠ (if candidate then "candidate_vcat" else "vcat") ∨ 3145728 ≤ offset)
    (h26 : q ≠ "out" ∨ 3145728 ≤ offset)
    : t.s26.mem q offset = initial.mem q offset := by
  rw [stage26_frame_run M candidate t.s25 t.s26 t.h26 q offset h26,
    stage25_frame_run M candidate t.s24 t.s25 t.h25 q offset h25,
    stage24_frame_run M candidate t.s23 t.s24 t.h24 q offset h24,
    stage23_frame_run M candidate t.s22 t.s23 t.h23 q offset h23,
    stage22_frame_run M candidate t.s21 t.s22 t.h22 q offset h22,
    (stage21_frame_run a b) M candidate t.s20 t.s21 t.h21 q offset h21,
    stage20_frame_run M candidate t.s19 t.s20 t.h20 q offset h20,
    (stage19_frame_run a b) M candidate t.s18 t.s19 t.h19 q offset h19,
    stage18_frame_run M candidate t.s17 t.s18 t.h18 q offset h18,
    stage17_frame_run M candidate t.s16 t.s17 t.h17 q offset h17,
    stage16_frame_run M candidate t.s15 t.s16 t.h16 q offset h16,
    (stage15_frame_run a b) M candidate t.s14 t.s15 t.h15 q offset h15,
    stage14_frame_run M candidate t.s13 t.s14 t.h14 q offset h14,
    (stage13_frame_run a b) M candidate t.s12 t.s13 t.h13 q offset h13,
    stage12_frame_run M candidate t.s11 t.s12 t.h12 q offset h12,
    stage11_frame_run M candidate t.s10 t.s11 t.h11 q offset h11,
    stage10_frame_run M candidate t.s9 t.s10 t.h10 q offset h10,
    (stage9_frame_run a b) M candidate t.s8 t.s9 t.h9 q offset h9,
    stage8_frame_run M candidate t.s7 t.s8 t.h8 q offset h8,
    (stage7_frame_run a b) M candidate t.s6 t.s7 t.h7 q offset h7,
    stage6_frame_run M candidate t.s5 t.s6 t.h6 q offset h6,
    stage5_frame_run M candidate t.s4 t.s5 t.h5 q offset h5,
    (stage4_frame_run a b) M candidate t.s3 t.s4 t.h4 q offset h4,
    stage3_frame_run M candidate t.s2 t.s3 t.h3 q offset h3,
    (stage2_frame_run a b) M candidate t.s1 t.s2 t.h2 q offset h2,
    stage1_frame_run M candidate t.s0 t.s1 t.h1 q offset h1,
    stage0_frame_run M candidate initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 3145728 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy")) (s : State α) :
    Safety.traceSafeList M bounds (stage0 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage0, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 3145728 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage1 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage1, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage2_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv" else "vdiv")) (s : State α) :
    Safety.traceSafeList M bounds ((stage2 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage2, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage3_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vdiv" else "vdiv"))
    (hw : n ≤ bounds (if candidate then "candidate_vtanh" else "vtanh")) (s : State α) :
    Safety.traceSafeList M bounds (stage3 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage3, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage4_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vtanh" else "vtanh"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul" else "vmul")) (s : State α) :
    Safety.traceSafeList M bounds ((stage4 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage4, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage5_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (hw : n ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid")) (s : State α) :
    Safety.traceSafeList M bounds (stage5 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage5, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage6_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage6 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage6, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage7_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv_1" else "vdiv_1")) (s : State α) :
    Safety.traceSafeList M bounds ((stage7 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage7, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage8_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vdiv_1" else "vdiv_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage8 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage8, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage9_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_2" else "vmul_2")) (s : State α) :
    Safety.traceSafeList M bounds ((stage9 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage9, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage10_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds "input1")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_3" else "vto_copy_3")) (s : State α) :
    Safety.traceSafeList M bounds (stage10 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage10, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage11_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_3" else "vto_copy_3"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_4" else "vmul_4")) (s : State α) :
    Safety.traceSafeList M bounds (stage11 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage11, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage12_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_3" else "vto_copy_3"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vmul_2" else "vmul_2"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_5" else "vmul_5")) (s : State α) :
    Safety.traceSafeList M bounds (stage12 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage12, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage13_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_4" else "vmul_4"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_6" else "vmul_6")) (s : State α) :
    Safety.traceSafeList M bounds ((stage13 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage13, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage14_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_6" else "vmul_6"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vtanh_backward" else "vtanh_backward")) (s : State α) :
    Safety.traceSafeList M bounds (stage14 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage14, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage15_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_backward" else "vtanh_backward"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv_2" else "vdiv_2")) (s : State α) :
    Safety.traceSafeList M bounds ((stage15 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage15, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage16_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_5" else "vmul_5"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_7" else "vmul_7")) (s : State α) :
    Safety.traceSafeList M bounds (stage16 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage16, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage17_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_5" else "vmul_5"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_8" else "vmul_8")) (s : State α) :
    Safety.traceSafeList M bounds (stage17 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage17, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage18_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_7" else "vmul_7"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (hw : n ≤ bounds (if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward")) (s : State α) :
    Safety.traceSafeList M bounds (stage18 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage18, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage19_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_8" else "vmul_8"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_9" else "vmul_9")) (s : State α) :
    Safety.traceSafeList M bounds ((stage19 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage19, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage20_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vmul_9" else "vmul_9"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vtanh" else "vtanh"))
    (hw : n ≤ bounds (if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage20 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage20, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage21_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv_3" else "vdiv_3")) (s : State α) :
    Safety.traceSafeList M bounds ((stage21 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage21, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage22_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vdiv_3" else "vdiv_3"))
    (hw : n ≤ bounds (if candidate then "candidate_vadd" else "vadd")) (s : State α) :
    Safety.traceSafeList M bounds (stage22 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage22, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage23_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vdiv_2" else "vdiv_2"))
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_4" else "vto_copy_4")) (s : State α) :
    Safety.traceSafeList M bounds (stage23 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage23, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage24_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 1572864)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_5" else "vto_copy_5")) (s : State α) :
    Safety.traceSafeList M bounds (stage24 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage24, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage25_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 3145728)
    (bounds : RegionName → Nat)
    (hr0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_5" else "vto_copy_5"))
    (hr1 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_4" else "vto_copy_4"))
    (hw : n ≤ bounds (if candidate then "candidate_vcat" else "vcat")) (s : State α) :
    Safety.traceSafeList M bounds (stage25 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage25, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage26_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 3145728)
    (bounds : RegionName → Nat)
    (hr0 : 3145728 ≤ bounds (if candidate then "candidate_vcat" else "vcat"))
    (hw : n ≤ bounds "out") (s : State α) :
    Safety.traceSafeList M bounds (stage26 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage26, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem trace_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (bounds : RegionName → Nat)
    (hx0 : 3145728 ≤ bounds "input0")
    (hx1 : 1572864 ≤ bounds "input1")
    (h0 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (h1 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1"))
    (h2 : 1572864 ≤ bounds (if candidate then "candidate_vdiv" else "vdiv"))
    (h3 : 1572864 ≤ bounds (if candidate then "candidate_vtanh" else "vtanh"))
    (h4 : 1572864 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (h5 : 1572864 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (h6 : 1572864 ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1"))
    (h7 : 1572864 ≤ bounds (if candidate then "candidate_vdiv_1" else "vdiv_1"))
    (h8 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1"))
    (h9 : 1572864 ≤ bounds (if candidate then "candidate_vmul_2" else "vmul_2"))
    (h10 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_3" else "vto_copy_3"))
    (h11 : 1572864 ≤ bounds (if candidate then "candidate_vmul_4" else "vmul_4"))
    (h12 : 1572864 ≤ bounds (if candidate then "candidate_vmul_5" else "vmul_5"))
    (h13 : 1572864 ≤ bounds (if candidate then "candidate_vmul_6" else "vmul_6"))
    (h14 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_backward" else "vtanh_backward"))
    (h15 : 1572864 ≤ bounds (if candidate then "candidate_vdiv_2" else "vdiv_2"))
    (h16 : 1572864 ≤ bounds (if candidate then "candidate_vmul_7" else "vmul_7"))
    (h17 : 1572864 ≤ bounds (if candidate then "candidate_vmul_8" else "vmul_8"))
    (h18 : 1572864 ≤ bounds (if candidate then "candidate_vsigmoid_backward" else "vsigmoid_backward"))
    (h19 : 1572864 ≤ bounds (if candidate then "candidate_vmul_9" else "vmul_9"))
    (h20 : 1572864 ≤ bounds (if candidate then "candidate_vtanh_backward_1" else "vtanh_backward_1"))
    (h21 : 1572864 ≤ bounds (if candidate then "candidate_vdiv_3" else "vdiv_3"))
    (h22 : 1572864 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (h23 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_4" else "vto_copy_4"))
    (h24 : 1572864 ≤ bounds (if candidate then "candidate_vto_copy_5" else "vto_copy_5"))
    (h25 : 3145728 ≤ bounds (if candidate then "candidate_vcat" else "vcat"))
    (h26 : 3145728 ≤ bounds "out")
    (initial : State α) (chain : (Trace a b) M candidate initial) :
    Safety.traceSafeList M bounds ((source a b) candidate).surfaceBody initial := by
  rw [(source_stages a b)]
  rw [Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 1572864 (by decide) bounds hx0 h0 initial, ?_⟩
  intro t0 hrun0
  have e0 : t0 = chain.s0 := Option.some.inj (hrun0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate 1572864 (by decide) bounds hx0 h1 chain.s0, ?_⟩
  intro t1 hrun1
  have e1 : t1 = chain.s1 := Option.some.inj (hrun1.symm.trans chain.h1)
  subst t1
  rw [Safety.traceSafeList_append]
  refine ⟨(stage2_safe a b) M candidate 1572864 (by decide) bounds h0 h2 chain.s1, ?_⟩
  intro t2 hrun2
  have e2 : t2 = chain.s2 := Option.some.inj (hrun2.symm.trans chain.h2)
  subst t2
  rw [Safety.traceSafeList_append]
  refine ⟨stage3_safe M candidate 1572864 (by decide) bounds h2 h3 chain.s2, ?_⟩
  intro t3 hrun3
  have e3 : t3 = chain.s3 := Option.some.inj (hrun3.symm.trans chain.h3)
  subst t3
  rw [Safety.traceSafeList_append]
  refine ⟨(stage4_safe a b) M candidate 1572864 (by decide) bounds h3 h4 chain.s3, ?_⟩
  intro t4 hrun4
  have e4 : t4 = chain.s4 := Option.some.inj (hrun4.symm.trans chain.h4)
  subst t4
  rw [Safety.traceSafeList_append]
  refine ⟨stage5_safe M candidate 1572864 (by decide) bounds h0 h5 chain.s4, ?_⟩
  intro t5 hrun5
  have e5 : t5 = chain.s5 := Option.some.inj (hrun5.symm.trans chain.h5)
  subst t5
  rw [Safety.traceSafeList_append]
  refine ⟨stage6_safe M candidate 1572864 (by decide) bounds h4 h5 h6 chain.s5, ?_⟩
  intro t6 hrun6
  have e6 : t6 = chain.s6 := Option.some.inj (hrun6.symm.trans chain.h6)
  subst t6
  rw [Safety.traceSafeList_append]
  refine ⟨(stage7_safe a b) M candidate 1572864 (by decide) bounds h1 h7 chain.s6, ?_⟩
  intro t7 hrun7
  have e7 : t7 = chain.s7 := Option.some.inj (hrun7.symm.trans chain.h7)
  subst t7
  rw [Safety.traceSafeList_append]
  refine ⟨stage8_safe M candidate 1572864 (by decide) bounds h7 h8 chain.s7, ?_⟩
  intro t8 hrun8
  have e8 : t8 = chain.s8 := Option.some.inj (hrun8.symm.trans chain.h8)
  subst t8
  rw [Safety.traceSafeList_append]
  refine ⟨(stage9_safe a b) M candidate 1572864 (by decide) bounds h8 h9 chain.s8, ?_⟩
  intro t9 hrun9
  have e9 : t9 = chain.s9 := Option.some.inj (hrun9.symm.trans chain.h9)
  subst t9
  rw [Safety.traceSafeList_append]
  refine ⟨stage10_safe M candidate 1572864 (by decide) bounds hx1 h10 chain.s9, ?_⟩
  intro t10 hrun10
  have e10 : t10 = chain.s10 := Option.some.inj (hrun10.symm.trans chain.h10)
  subst t10
  rw [Safety.traceSafeList_append]
  refine ⟨stage11_safe M candidate 1572864 (by decide) bounds h10 h6 h11 chain.s10, ?_⟩
  intro t11 hrun11
  have e11 : t11 = chain.s11 := Option.some.inj (hrun11.symm.trans chain.h11)
  subst t11
  rw [Safety.traceSafeList_append]
  refine ⟨stage12_safe M candidate 1572864 (by decide) bounds h10 h9 h12 chain.s11, ?_⟩
  intro t12 hrun12
  have e12 : t12 = chain.s12 := Option.some.inj (hrun12.symm.trans chain.h12)
  subst t12
  rw [Safety.traceSafeList_append]
  refine ⟨(stage13_safe a b) M candidate 1572864 (by decide) bounds h11 h13 chain.s12, ?_⟩
  intro t13 hrun13
  have e13 : t13 = chain.s13 := Option.some.inj (hrun13.symm.trans chain.h13)
  subst t13
  rw [Safety.traceSafeList_append]
  refine ⟨stage14_safe M candidate 1572864 (by decide) bounds h13 h8 h14 chain.s13, ?_⟩
  intro t14 hrun14
  have e14 : t14 = chain.s14 := Option.some.inj (hrun14.symm.trans chain.h14)
  subst t14
  rw [Safety.traceSafeList_append]
  refine ⟨(stage15_safe a b) M candidate 1572864 (by decide) bounds h14 h15 chain.s14, ?_⟩
  intro t15 hrun15
  have e15 : t15 = chain.s15 := Option.some.inj (hrun15.symm.trans chain.h15)
  subst t15
  rw [Safety.traceSafeList_append]
  refine ⟨stage16_safe M candidate 1572864 (by decide) bounds h12 h4 h16 chain.s15, ?_⟩
  intro t16 hrun16
  have e16 : t16 = chain.s16 := Option.some.inj (hrun16.symm.trans chain.h16)
  subst t16
  rw [Safety.traceSafeList_append]
  refine ⟨stage17_safe M candidate 1572864 (by decide) bounds h12 h5 h17 chain.s16, ?_⟩
  intro t17 hrun17
  have e17 : t17 = chain.s17 := Option.some.inj (hrun17.symm.trans chain.h17)
  subst t17
  rw [Safety.traceSafeList_append]
  refine ⟨stage18_safe M candidate 1572864 (by decide) bounds h16 h5 h18 chain.s17, ?_⟩
  intro t18 hrun18
  have e18 : t18 = chain.s18 := Option.some.inj (hrun18.symm.trans chain.h18)
  subst t18
  rw [Safety.traceSafeList_append]
  refine ⟨(stage19_safe a b) M candidate 1572864 (by decide) bounds h17 h19 chain.s18, ?_⟩
  intro t19 hrun19
  have e19 : t19 = chain.s19 := Option.some.inj (hrun19.symm.trans chain.h19)
  subst t19
  rw [Safety.traceSafeList_append]
  refine ⟨stage20_safe M candidate 1572864 (by decide) bounds h19 h3 h20 chain.s19, ?_⟩
  intro t20 hrun20
  have e20 : t20 = chain.s20 := Option.some.inj (hrun20.symm.trans chain.h20)
  subst t20
  rw [Safety.traceSafeList_append]
  refine ⟨(stage21_safe a b) M candidate 1572864 (by decide) bounds h20 h21 chain.s20, ?_⟩
  intro t21 hrun21
  have e21 : t21 = chain.s21 := Option.some.inj (hrun21.symm.trans chain.h21)
  subst t21
  rw [Safety.traceSafeList_append]
  refine ⟨stage22_safe M candidate 1572864 (by decide) bounds h18 h21 h22 chain.s21, ?_⟩
  intro t22 hrun22
  have e22 : t22 = chain.s22 := Option.some.inj (hrun22.symm.trans chain.h22)
  subst t22
  rw [Safety.traceSafeList_append]
  refine ⟨stage23_safe M candidate 1572864 (by decide) bounds h15 h23 chain.s22, ?_⟩
  intro t23 hrun23
  have e23 : t23 = chain.s23 := Option.some.inj (hrun23.symm.trans chain.h23)
  subst t23
  rw [Safety.traceSafeList_append]
  refine ⟨stage24_safe M candidate 1572864 (by decide) bounds h22 h24 chain.s23, ?_⟩
  intro t24 hrun24
  have e24 : t24 = chain.s24 := Option.some.inj (hrun24.symm.trans chain.h24)
  subst t24
  rw [Safety.traceSafeList_append]
  refine ⟨stage25_safe M candidate 3145728 (by decide) bounds h24 h23 h25 chain.s24, ?_⟩
  intro t25 hrun25
  have e25 : t25 = chain.s25 := Option.some.inj (hrun25.symm.trans chain.h25)
  subst t25
  exact stage26_safe M candidate 3145728 (by decide) bounds h25 h26 chain.s25

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[3145728],"input0"⟩, ⟨.bf16,[1572864],"input1"⟩]
  outputs := [⟨.bf16,[3145728],"out"⟩]
  scratch := [⟨.real,[1572864],"vto_copy"⟩,
    ⟨.real,[1572864],"vto_copy_1"⟩,
    ⟨.real,[1572864],"vdiv"⟩,
    ⟨.real,[1572864],"vtanh"⟩,
    ⟨.real,[1572864],"vmul"⟩,
    ⟨.real,[1572864],"vsigmoid"⟩,
    ⟨.real,[1572864],"vmul_1"⟩,
    ⟨.real,[1572864],"vdiv_1"⟩,
    ⟨.real,[1572864],"vtanh_1"⟩,
    ⟨.real,[1572864],"vmul_2"⟩,
    ⟨.real,[1572864],"vto_copy_3"⟩,
    ⟨.real,[1572864],"vmul_4"⟩,
    ⟨.real,[1572864],"vmul_5"⟩,
    ⟨.real,[1572864],"vmul_6"⟩,
    ⟨.real,[1572864],"vtanh_backward"⟩,
    ⟨.real,[1572864],"vdiv_2"⟩,
    ⟨.real,[1572864],"vmul_7"⟩,
    ⟨.real,[1572864],"vmul_8"⟩,
    ⟨.real,[1572864],"vsigmoid_backward"⟩,
    ⟨.real,[1572864],"vmul_9"⟩,
    ⟨.real,[1572864],"vtanh_backward_1"⟩,
    ⟨.real,[1572864],"vdiv_3"⟩,
    ⟨.real,[1572864],"vadd"⟩,
    ⟨.bf16,[1572864],"vto_copy_4"⟩,
    ⟨.bf16,[1572864],"vto_copy_5"⟩,
    ⟨.bf16,[3145728],"vcat"⟩,
    ⟨.real,[1572864],"candidate_vto_copy"⟩,
    ⟨.real,[1572864],"candidate_vto_copy_1"⟩,
    ⟨.real,[1572864],"candidate_vdiv"⟩,
    ⟨.real,[1572864],"candidate_vtanh"⟩,
    ⟨.real,[1572864],"candidate_vmul"⟩,
    ⟨.real,[1572864],"candidate_vsigmoid"⟩,
    ⟨.real,[1572864],"candidate_vmul_1"⟩,
    ⟨.real,[1572864],"candidate_vdiv_1"⟩,
    ⟨.real,[1572864],"candidate_vtanh_1"⟩,
    ⟨.real,[1572864],"candidate_vmul_2"⟩,
    ⟨.real,[1572864],"candidate_vto_copy_3"⟩,
    ⟨.real,[1572864],"candidate_vmul_4"⟩,
    ⟨.real,[1572864],"candidate_vmul_5"⟩,
    ⟨.real,[1572864],"candidate_vmul_6"⟩,
    ⟨.real,[1572864],"candidate_vtanh_backward"⟩,
    ⟨.real,[1572864],"candidate_vdiv_2"⟩,
    ⟨.real,[1572864],"candidate_vmul_7"⟩,
    ⟨.real,[1572864],"candidate_vmul_8"⟩,
    ⟨.real,[1572864],"candidate_vsigmoid_backward"⟩,
    ⟨.real,[1572864],"candidate_vmul_9"⟩,
    ⟨.real,[1572864],"candidate_vtanh_backward_1"⟩,
    ⟨.real,[1572864],"candidate_vdiv_3"⟩,
    ⟨.real,[1572864],"candidate_vadd"⟩,
    ⟨.bf16,[1572864],"candidate_vto_copy_4"⟩,
    ⟨.bf16,[1572864],"candidate_vto_copy_5"⟩,
    ⟨.bf16,[3145728],"candidate_vcat"⟩]
  buffers := ["input0", "input1", "out", "vto_copy", "vto_copy_1", "vdiv", "vtanh", "vmul", "vsigmoid", "vmul_1", "vdiv_1", "vtanh_1", "vmul_2", "vto_copy_3", "vmul_4", "vmul_5", "vmul_6", "vtanh_backward", "vdiv_2", "vmul_7", "vmul_8", "vsigmoid_backward", "vmul_9", "vtanh_backward_1", "vdiv_3", "vadd", "vto_copy_4", "vto_copy_5", "vcat", "candidate_vto_copy", "candidate_vto_copy_1", "candidate_vdiv", "candidate_vtanh", "candidate_vmul", "candidate_vsigmoid", "candidate_vmul_1", "candidate_vdiv_1", "candidate_vtanh_1", "candidate_vmul_2", "candidate_vto_copy_3", "candidate_vmul_4", "candidate_vmul_5", "candidate_vmul_6", "candidate_vtanh_backward", "candidate_vdiv_2", "candidate_vmul_7", "candidate_vmul_8", "candidate_vsigmoid_backward", "candidate_vmul_9", "candidate_vtanh_backward_1", "candidate_vdiv_3", "candidate_vadd", "candidate_vto_copy_4", "candidate_vto_copy_5", "candidate_vcat"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline (a b : ℝ) {α : Type} (M : Algebra α) (candidate : Bool)
    (allowed : (io α).Inputs → Prop) :
    ProgramIO.Implementation (io α) allowed .exactCells where
  schedule := fun _ => [{kernel := (source a b) candidate, backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Complete safe successful typed IO equivalence of the actual source graph. -/
theorem equivalent (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α)
    (allowed : (io α).Inputs → Prop) :
    ((pipeline a b) M Bool.false allowed).Equivalent ((pipeline a b) M Bool.true allowed) := by
  intro vals _ bounds boundedIO initial _
  change (io α).InBounds bounds vals at boundedIO
  have hx0 : 3145728 ≤ bounds "input0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [3145728] (i,PUnit.unit) < bounds "input0" := boundedIO.2.1 (0 : Fin 2) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hx1 : 1572864 ≤ bounds "input1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "input1" := boundedIO.2.1 (1 : Fin 2) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 3145728 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [3145728] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h0 : 1572864 ≤ bounds "vto_copy" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vto_copy" := boundedIO.2.2.2 (0 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h1 : 1572864 ≤ bounds "vto_copy_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vto_copy_1" := boundedIO.2.2.2 (1 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h2 : 1572864 ≤ bounds "vdiv" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vdiv" := boundedIO.2.2.2 (2 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h3 : 1572864 ≤ bounds "vtanh" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vtanh" := boundedIO.2.2.2 (3 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h4 : 1572864 ≤ bounds "vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul" := boundedIO.2.2.2 (4 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h5 : 1572864 ≤ bounds "vsigmoid" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vsigmoid" := boundedIO.2.2.2 (5 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h6 : 1572864 ≤ bounds "vmul_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_1" := boundedIO.2.2.2 (6 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h7 : 1572864 ≤ bounds "vdiv_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vdiv_1" := boundedIO.2.2.2 (7 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h8 : 1572864 ≤ bounds "vtanh_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vtanh_1" := boundedIO.2.2.2 (8 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h9 : 1572864 ≤ bounds "vmul_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_2" := boundedIO.2.2.2 (9 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h10 : 1572864 ≤ bounds "vto_copy_3" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vto_copy_3" := boundedIO.2.2.2 (10 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h11 : 1572864 ≤ bounds "vmul_4" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_4" := boundedIO.2.2.2 (11 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h12 : 1572864 ≤ bounds "vmul_5" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_5" := boundedIO.2.2.2 (12 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h13 : 1572864 ≤ bounds "vmul_6" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_6" := boundedIO.2.2.2 (13 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h14 : 1572864 ≤ bounds "vtanh_backward" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vtanh_backward" := boundedIO.2.2.2 (14 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h15 : 1572864 ≤ bounds "vdiv_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vdiv_2" := boundedIO.2.2.2 (15 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h16 : 1572864 ≤ bounds "vmul_7" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_7" := boundedIO.2.2.2 (16 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h17 : 1572864 ≤ bounds "vmul_8" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_8" := boundedIO.2.2.2 (17 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h18 : 1572864 ≤ bounds "vsigmoid_backward" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vsigmoid_backward" := boundedIO.2.2.2 (18 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h19 : 1572864 ≤ bounds "vmul_9" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vmul_9" := boundedIO.2.2.2 (19 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h20 : 1572864 ≤ bounds "vtanh_backward_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vtanh_backward_1" := boundedIO.2.2.2 (20 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h21 : 1572864 ≤ bounds "vdiv_3" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vdiv_3" := boundedIO.2.2.2 (21 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h22 : 1572864 ≤ bounds "vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vadd" := boundedIO.2.2.2 (22 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h23 : 1572864 ≤ bounds "vto_copy_4" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vto_copy_4" := boundedIO.2.2.2 (23 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h24 : 1572864 ≤ bounds "vto_copy_5" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "vto_copy_5" := boundedIO.2.2.2 (24 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h25 : 3145728 ≤ bounds "vcat" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [3145728] (i,PUnit.unit) < bounds "vcat" := boundedIO.2.2.2 (25 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h26 : 1572864 ≤ bounds "candidate_vto_copy" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vto_copy" := boundedIO.2.2.2 (26 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h27 : 1572864 ≤ bounds "candidate_vto_copy_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vto_copy_1" := boundedIO.2.2.2 (27 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h28 : 1572864 ≤ bounds "candidate_vdiv" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vdiv" := boundedIO.2.2.2 (28 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h29 : 1572864 ≤ bounds "candidate_vtanh" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vtanh" := boundedIO.2.2.2 (29 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h30 : 1572864 ≤ bounds "candidate_vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul" := boundedIO.2.2.2 (30 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h31 : 1572864 ≤ bounds "candidate_vsigmoid" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vsigmoid" := boundedIO.2.2.2 (31 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h32 : 1572864 ≤ bounds "candidate_vmul_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_1" := boundedIO.2.2.2 (32 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h33 : 1572864 ≤ bounds "candidate_vdiv_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vdiv_1" := boundedIO.2.2.2 (33 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h34 : 1572864 ≤ bounds "candidate_vtanh_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vtanh_1" := boundedIO.2.2.2 (34 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h35 : 1572864 ≤ bounds "candidate_vmul_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_2" := boundedIO.2.2.2 (35 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h36 : 1572864 ≤ bounds "candidate_vto_copy_3" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vto_copy_3" := boundedIO.2.2.2 (36 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h37 : 1572864 ≤ bounds "candidate_vmul_4" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_4" := boundedIO.2.2.2 (37 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h38 : 1572864 ≤ bounds "candidate_vmul_5" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_5" := boundedIO.2.2.2 (38 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h39 : 1572864 ≤ bounds "candidate_vmul_6" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_6" := boundedIO.2.2.2 (39 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h40 : 1572864 ≤ bounds "candidate_vtanh_backward" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vtanh_backward" := boundedIO.2.2.2 (40 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h41 : 1572864 ≤ bounds "candidate_vdiv_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vdiv_2" := boundedIO.2.2.2 (41 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h42 : 1572864 ≤ bounds "candidate_vmul_7" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_7" := boundedIO.2.2.2 (42 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h43 : 1572864 ≤ bounds "candidate_vmul_8" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_8" := boundedIO.2.2.2 (43 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h44 : 1572864 ≤ bounds "candidate_vsigmoid_backward" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vsigmoid_backward" := boundedIO.2.2.2 (44 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h45 : 1572864 ≤ bounds "candidate_vmul_9" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vmul_9" := boundedIO.2.2.2 (45 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h46 : 1572864 ≤ bounds "candidate_vtanh_backward_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vtanh_backward_1" := boundedIO.2.2.2 (46 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h47 : 1572864 ≤ bounds "candidate_vdiv_3" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vdiv_3" := boundedIO.2.2.2 (47 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h48 : 1572864 ≤ bounds "candidate_vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vadd" := boundedIO.2.2.2 (48 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h49 : 1572864 ≤ bounds "candidate_vto_copy_4" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vto_copy_4" := boundedIO.2.2.2 (49 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h50 : 1572864 ≤ bounds "candidate_vto_copy_5" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [1572864] (i,PUnit.unit) < bounds "candidate_vto_copy_5" := boundedIO.2.2.2 (50 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h51 : 3145728 ≤ bounds "candidate_vcat" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [3145728] (i,PUnit.unit) < bounds "candidate_vcat" := boundedIO.2.2.2 (51 : Fin 52) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := (source a b) Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty ((Trace a b) M Bool.false seed) := ⟨(trace a b) M Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty ((Trace a b) M Bool.true seed) := ⟨(trace a b) M Bool.true seed⟩
  refine ⟨?_, ?_, left.s26, right.s26, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact (trace_safe a b) M Bool.false bounds hx0 hx1 h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 h16 h17 h18 h19 h20 h21 h22 h23 h24 h25 hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact (trace_safe a b) M Bool.true bounds hx0 hx1 h26 h27 h28 h29 h30 h31 h32 h33 h34 h35 h36 h37 h38 h39 h40 h41 h42 h43 h44 h45 h46 h47 h48 h49 h50 h51 hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      (trace_run a b) M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      (trace_run a b) M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s26.mem "out" (TileShape.linearIndex [3145728] j)) =
      mapCell id (right.s26.mem "out" (TileShape.linearIndex [3145728] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) ((trace_same_output a b) M seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 3145728) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [3145728] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := 1572864) q "vto_copy" offset fun i => by
      have h : q ≠ "vto_copy" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (0 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := 1572864) q "vto_copy_1" offset fun i => by
      have h : q ≠ "vto_copy_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (1 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := 1572864) q "vdiv" offset fun i => by
      have h : q ≠ "vdiv" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (2 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := 1572864) q "vtanh" offset fun i => by
      have h : q ≠ "vtanh" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (3 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o4 := outside_of_lanes (n := 1572864) q "vmul" offset fun i => by
      have h : q ≠ "vmul" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (4 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o5 := outside_of_lanes (n := 1572864) q "vsigmoid" offset fun i => by
      have h : q ≠ "vsigmoid" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (5 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o6 := outside_of_lanes (n := 1572864) q "vmul_1" offset fun i => by
      have h : q ≠ "vmul_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (6 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o7 := outside_of_lanes (n := 1572864) q "vdiv_1" offset fun i => by
      have h : q ≠ "vdiv_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (7 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o8 := outside_of_lanes (n := 1572864) q "vtanh_1" offset fun i => by
      have h : q ≠ "vtanh_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (8 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o9 := outside_of_lanes (n := 1572864) q "vmul_2" offset fun i => by
      have h : q ≠ "vmul_2" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (9 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o10 := outside_of_lanes (n := 1572864) q "vto_copy_3" offset fun i => by
      have h : q ≠ "vto_copy_3" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (10 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o11 := outside_of_lanes (n := 1572864) q "vmul_4" offset fun i => by
      have h : q ≠ "vmul_4" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (11 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o12 := outside_of_lanes (n := 1572864) q "vmul_5" offset fun i => by
      have h : q ≠ "vmul_5" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (12 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o13 := outside_of_lanes (n := 1572864) q "vmul_6" offset fun i => by
      have h : q ≠ "vmul_6" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (13 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o14 := outside_of_lanes (n := 1572864) q "vtanh_backward" offset fun i => by
      have h : q ≠ "vtanh_backward" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (14 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o15 := outside_of_lanes (n := 1572864) q "vdiv_2" offset fun i => by
      have h : q ≠ "vdiv_2" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (15 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o16 := outside_of_lanes (n := 1572864) q "vmul_7" offset fun i => by
      have h : q ≠ "vmul_7" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (16 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o17 := outside_of_lanes (n := 1572864) q "vmul_8" offset fun i => by
      have h : q ≠ "vmul_8" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (17 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o18 := outside_of_lanes (n := 1572864) q "vsigmoid_backward" offset fun i => by
      have h : q ≠ "vsigmoid_backward" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (18 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o19 := outside_of_lanes (n := 1572864) q "vmul_9" offset fun i => by
      have h : q ≠ "vmul_9" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (19 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o20 := outside_of_lanes (n := 1572864) q "vtanh_backward_1" offset fun i => by
      have h : q ≠ "vtanh_backward_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (20 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o21 := outside_of_lanes (n := 1572864) q "vdiv_3" offset fun i => by
      have h : q ≠ "vdiv_3" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (21 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o22 := outside_of_lanes (n := 1572864) q "vadd" offset fun i => by
      have h : q ≠ "vadd" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (22 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o23 := outside_of_lanes (n := 1572864) q "vto_copy_4" offset fun i => by
      have h : q ≠ "vto_copy_4" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (23 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o24 := outside_of_lanes (n := 1572864) q "vto_copy_5" offset fun i => by
      have h : q ≠ "vto_copy_5" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (24 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o25 := outside_of_lanes (n := 3145728) q "vcat" offset fun i => by
      have h : q ≠ "vcat" ∨ offset ≠ TileShape.linearIndex [3145728] (i,PUnit.unit) := outside.2 (25 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact ((trace_frame a b) M Bool.false seed left q offset o0 o1 o2 o3 o4 o5 o6 o7 o8 o9 o10 o11 o12 o13 o14 o15 o16 o17 o18 o19 o20 o21 o22 o23 o24 o25 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 3145728) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [3145728] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o26 := outside_of_lanes (n := 1572864) q "candidate_vto_copy" offset fun i => by
      have h : q ≠ "candidate_vto_copy" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (26 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o27 := outside_of_lanes (n := 1572864) q "candidate_vto_copy_1" offset fun i => by
      have h : q ≠ "candidate_vto_copy_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (27 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o28 := outside_of_lanes (n := 1572864) q "candidate_vdiv" offset fun i => by
      have h : q ≠ "candidate_vdiv" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (28 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o29 := outside_of_lanes (n := 1572864) q "candidate_vtanh" offset fun i => by
      have h : q ≠ "candidate_vtanh" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (29 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o30 := outside_of_lanes (n := 1572864) q "candidate_vmul" offset fun i => by
      have h : q ≠ "candidate_vmul" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (30 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o31 := outside_of_lanes (n := 1572864) q "candidate_vsigmoid" offset fun i => by
      have h : q ≠ "candidate_vsigmoid" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (31 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o32 := outside_of_lanes (n := 1572864) q "candidate_vmul_1" offset fun i => by
      have h : q ≠ "candidate_vmul_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (32 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o33 := outside_of_lanes (n := 1572864) q "candidate_vdiv_1" offset fun i => by
      have h : q ≠ "candidate_vdiv_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (33 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o34 := outside_of_lanes (n := 1572864) q "candidate_vtanh_1" offset fun i => by
      have h : q ≠ "candidate_vtanh_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (34 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o35 := outside_of_lanes (n := 1572864) q "candidate_vmul_2" offset fun i => by
      have h : q ≠ "candidate_vmul_2" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (35 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o36 := outside_of_lanes (n := 1572864) q "candidate_vto_copy_3" offset fun i => by
      have h : q ≠ "candidate_vto_copy_3" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (36 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o37 := outside_of_lanes (n := 1572864) q "candidate_vmul_4" offset fun i => by
      have h : q ≠ "candidate_vmul_4" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (37 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o38 := outside_of_lanes (n := 1572864) q "candidate_vmul_5" offset fun i => by
      have h : q ≠ "candidate_vmul_5" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (38 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o39 := outside_of_lanes (n := 1572864) q "candidate_vmul_6" offset fun i => by
      have h : q ≠ "candidate_vmul_6" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (39 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o40 := outside_of_lanes (n := 1572864) q "candidate_vtanh_backward" offset fun i => by
      have h : q ≠ "candidate_vtanh_backward" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (40 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o41 := outside_of_lanes (n := 1572864) q "candidate_vdiv_2" offset fun i => by
      have h : q ≠ "candidate_vdiv_2" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (41 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o42 := outside_of_lanes (n := 1572864) q "candidate_vmul_7" offset fun i => by
      have h : q ≠ "candidate_vmul_7" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (42 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o43 := outside_of_lanes (n := 1572864) q "candidate_vmul_8" offset fun i => by
      have h : q ≠ "candidate_vmul_8" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (43 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o44 := outside_of_lanes (n := 1572864) q "candidate_vsigmoid_backward" offset fun i => by
      have h : q ≠ "candidate_vsigmoid_backward" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (44 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o45 := outside_of_lanes (n := 1572864) q "candidate_vmul_9" offset fun i => by
      have h : q ≠ "candidate_vmul_9" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (45 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o46 := outside_of_lanes (n := 1572864) q "candidate_vtanh_backward_1" offset fun i => by
      have h : q ≠ "candidate_vtanh_backward_1" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (46 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o47 := outside_of_lanes (n := 1572864) q "candidate_vdiv_3" offset fun i => by
      have h : q ≠ "candidate_vdiv_3" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (47 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o48 := outside_of_lanes (n := 1572864) q "candidate_vadd" offset fun i => by
      have h : q ≠ "candidate_vadd" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (48 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o49 := outside_of_lanes (n := 1572864) q "candidate_vto_copy_4" offset fun i => by
      have h : q ≠ "candidate_vto_copy_4" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (49 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o50 := outside_of_lanes (n := 1572864) q "candidate_vto_copy_5" offset fun i => by
      have h : q ≠ "candidate_vto_copy_5" ∨ offset ≠ TileShape.linearIndex [1572864] (i,PUnit.unit) := outside.2 (50 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o51 := outside_of_lanes (n := 3145728) q "candidate_vcat" offset fun i => by
      have h : q ≠ "candidate_vcat" ∨ offset ≠ TileShape.linearIndex [3145728] (i,PUnit.unit) := outside.2 (51 : Fin 52) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact ((trace_frame a b) M Bool.true seed right q offset o26 o27 o28 o29 o30 o31 o32 o33 o34 o35 o36 o37 o38 o39 o40 o41 o42 o43 o44 o45 o46 o47 o48 o49 o50 o51 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.SiTUBackwardFamily
