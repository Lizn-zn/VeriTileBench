import bench.support.FP.PointwiseScratch

/-! Exact source-preserving staged IO equivalence for the bounded-tanh/SiTU
forward family. All FP primitives, loads, conversions and arithmetic order are
retained; no numerical rewrite or new restriction on input values is used. -/
namespace VeriTile.Triton.FP.SiTUForwardFamily
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (a b : ℝ) (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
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
  let vmul_3_ptr : RegionName := if candidate then "candidate_vmul_3" else "vmul_3"
  let vto_copy_2_ptr : RegionName := if candidate then "candidate_vto_copy_2" else "vto_copy_2"
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(786432)) % $(2)) * $(n)) + (((r0_z / $(6144)) % $(128)) * $(12288)) + (r0_z % $(6144))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(n))
    r1_value = tl.load($(input0_ptr) + ((((r1_z / $(786432)) % $(2)) * $(n)) + (((r1_z / $(6144)) % $(128)) * $(12288)) + (r1_z % $(6144)) + $(6144)), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(n))
    r2_value = (tl.load($(vto_copy_ptr) + ((((r2_z / $(786432)) % $(2)) * $(786432)) + (((r2_z / $(6144)) % $(128)) * $(6144)) + (r2_z % $(6144))), dtype=tl.float32) / $((a : ℝ)))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vdiv_ptr) + r2_z, r2_value)
    r3_z = tl.arange($(n))
    r3_value = tl.tanh(tl.load($(vdiv_ptr) + ((((r3_z / $(786432)) % $(2)) * $(786432)) + (((r3_z / $(6144)) % $(128)) * $(6144)) + (r3_z % $(6144))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vtanh_ptr) + r3_z, r3_value)
    r4_z = tl.arange($(n))
    r4_value = (tl.load($(vtanh_ptr) + ((((r4_z / $(786432)) % $(2)) * $(786432)) + (((r4_z / $(6144)) % $(128)) * $(6144)) + (r4_z % $(6144))), dtype=tl.float32) * $((a : ℝ)))
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(vmul_ptr) + r4_z, r4_value)
    r5_z = tl.arange($(n))
    r5_value = tl.sigmoid(tl.load($(vto_copy_ptr) + ((((r5_z / $(786432)) % $(2)) * $(786432)) + (((r5_z / $(6144)) % $(128)) * $(6144)) + (r5_z % $(6144))), dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(n)])
    tl.store($(vsigmoid_ptr) + r5_z, r5_value)
    r6_z = tl.arange($(n))
    r6_value = (tl.load($(vmul_ptr) + ((((r6_z / $(786432)) % $(2)) * $(786432)) + (((r6_z / $(6144)) % $(128)) * $(6144)) + (r6_z % $(6144))), dtype=tl.float32) * tl.load($(vsigmoid_ptr) + ((((r6_z / $(786432)) % $(2)) * $(786432)) + (((r6_z / $(6144)) % $(128)) * $(6144)) + (r6_z % $(6144))), dtype=tl.float32))
    r6_value = r6_value.to(tl.float32)
    r6_value = tl.broadcast_to(r6_value, [$(n)])
    tl.store($(vmul_1_ptr) + r6_z, r6_value)
    r7_z = tl.arange($(n))
    r7_value = (tl.load($(vto_copy_1_ptr) + ((((r7_z / $(786432)) % $(2)) * $(786432)) + (((r7_z / $(6144)) % $(128)) * $(6144)) + (r7_z % $(6144))), dtype=tl.float32) / $((b : ℝ)))
    r7_value = r7_value.to(tl.float32)
    r7_value = tl.broadcast_to(r7_value, [$(n)])
    tl.store($(vdiv_1_ptr) + r7_z, r7_value)
    r8_z = tl.arange($(n))
    r8_value = tl.tanh(tl.load($(vdiv_1_ptr) + ((((r8_z / $(786432)) % $(2)) * $(786432)) + (((r8_z / $(6144)) % $(128)) * $(6144)) + (r8_z % $(6144))), dtype=tl.float32))
    r8_value = r8_value.to(tl.float32)
    r8_value = tl.broadcast_to(r8_value, [$(n)])
    tl.store($(vtanh_1_ptr) + r8_z, r8_value)
    r9_z = tl.arange($(n))
    r9_value = (tl.load($(vtanh_1_ptr) + ((((r9_z / $(786432)) % $(2)) * $(786432)) + (((r9_z / $(6144)) % $(128)) * $(6144)) + (r9_z % $(6144))), dtype=tl.float32) * $((b : ℝ)))
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(n)])
    tl.store($(vmul_2_ptr) + r9_z, r9_value)
    r10_z = tl.arange($(n))
    r10_value = (tl.load($(vmul_1_ptr) + ((((r10_z / $(786432)) % $(2)) * $(786432)) + (((r10_z / $(6144)) % $(128)) * $(6144)) + (r10_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_2_ptr) + ((((r10_z / $(786432)) % $(2)) * $(786432)) + (((r10_z / $(6144)) % $(128)) * $(6144)) + (r10_z % $(6144))), dtype=tl.float32))
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(n)])
    tl.store($(vmul_3_ptr) + r10_z, r10_value)
    r11_z = tl.arange($(n))
    r11_value = tl.load($(vmul_3_ptr) + ((((r11_z / $(786432)) % $(2)) * $(786432)) + (((r11_z / $(6144)) % $(128)) * $(6144)) + (r11_z % $(6144))), dtype=tl.float32)
    r11_value = r11_value.to(tl.bfloat16)
    r11_value = tl.broadcast_to(r11_value, [$(n)])
    tl.store($(vto_copy_2_ptr) + r11_z, r11_value)
    z = tl.arange($(n))
    value = tl.load($(vto_copy_2_ptr) + ((((z / $(786432)) % $(2)) * $(786432)) + (((z / $(6144)) % $(128)) * $(6144)) + (z % $(6144))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(786432)) % $(2)) * $(n)) + (((r0_z / $(6144)) % $(128)) * $(12288)) + (r0_z % $(6144))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
  }

def stage0Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage0 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage0, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage1 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  triton {
    r1_z = tl.arange($(n))
    r1_value = tl.load($(input0_ptr) + ((((r1_z / $(786432)) % $(2)) * $(n)) + (((r1_z / $(6144)) % $(128)) * $(12288)) + (r1_z % $(6144)) + $(6144)), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r1_z, r1_value)
  }

def stage1Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage1 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage1, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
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
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage10 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  let vmul_2_ptr : RegionName := if candidate then "candidate_vmul_2" else "vmul_2"
  let vmul_3_ptr : RegionName := if candidate then "candidate_vmul_3" else "vmul_3"
  triton {
    r10_z = tl.arange($(n))
    r10_value = (tl.load($(vmul_1_ptr) + ((((r10_z / $(786432)) % $(2)) * $(786432)) + (((r10_z / $(6144)) % $(128)) * $(6144)) + (r10_z % $(6144))), dtype=tl.float32) * tl.load($(vmul_2_ptr) + ((((r10_z / $(786432)) % $(2)) * $(786432)) + (((r10_z / $(6144)) % $(128)) * $(6144)) + (r10_z % $(6144))), dtype=tl.float32))
    r10_value = r10_value.to(tl.float32)
    r10_value = tl.broadcast_to(r10_value, [$(n)])
    tl.store($(vmul_3_ptr) + r10_z, r10_value)
  }

def stage10Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage10 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage10, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage11 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_3_ptr : RegionName := if candidate then "candidate_vmul_3" else "vmul_3"
  let vto_copy_2_ptr : RegionName := if candidate then "candidate_vto_copy_2" else "vto_copy_2"
  triton {
    r11_z = tl.arange($(n))
    r11_value = tl.load($(vmul_3_ptr) + ((((r11_z / $(786432)) % $(2)) * $(786432)) + (((r11_z / $(6144)) % $(128)) * $(6144)) + (r11_z % $(6144))), dtype=tl.float32)
    r11_value = r11_value.to(tl.bfloat16)
    r11_value = tl.broadcast_to(r11_value, [$(n)])
    tl.store($(vto_copy_2_ptr) + r11_z, r11_value)
  }

def stage11Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage11 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage11, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage12 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vto_copy_2_ptr : RegionName := if candidate then "candidate_vto_copy_2" else "vto_copy_2"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vto_copy_2_ptr) + ((((z / $(786432)) % $(2)) * $(786432)) + (((z / $(6144)) % $(128)) * $(6144)) + (z % $(6144))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def stage12Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage12 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage12, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

/-- Every complete source statement occurs in the decomposition. -/
theorem source_stages (a b : ℝ) (candidate : Bool) (n : Nat) :
    ((source a b) candidate n).surfaceBody =
      (stage0 candidate n).surfaceBody ++ ((stage1 candidate n).surfaceBody ++ (((stage2 a b) candidate n).surfaceBody ++ ((stage3 candidate n).surfaceBody ++ (((stage4 a b) candidate n).surfaceBody ++ ((stage5 candidate n).surfaceBody ++ ((stage6 candidate n).surfaceBody ++ (((stage7 a b) candidate n).surfaceBody ++ ((stage8 candidate n).surfaceBody ++ (((stage9 a b) candidate n).surfaceBody ++ ((stage10 candidate n).surfaceBody ++ ((stage11 candidate n).surfaceBody ++ ((stage12 candidate n).surfaceBody)))))))))))) := by rfl

theorem normalized (n : Nat) (bounded : n ≤ 1572864) (i : Fin n) :
    ((((i.val / 786432) % 2) * 786432) + (((i.val / 6144) % 128) * 6144) + (i.val % 6144)) = i.val := by
  have hi := i.isLt
  omega

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ n ≤ offset) :
    (stage0Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ n ≤ offset) :
    (stage1Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage2_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ n ≤ offset) :
    ((stage2Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage3_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vtanh" else "vtanh") ∨ n ≤ offset) :
    (stage3Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage4_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    ((stage4Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage5_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ n ≤ offset) :
    (stage5Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage6_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ n ≤ offset) :
    (stage6Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage6Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage7_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv_1" else "vdiv_1") ∨ n ≤ offset) :
    ((stage7Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage7Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage8_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vtanh_1" else "vtanh_1") ∨ n ≤ offset) :
    (stage8Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage8Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage9_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_2" else "vmul_2") ∨ n ≤ offset) :
    ((stage9Execution a b) M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage9Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage10_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_3" else "vmul_3") ∨ n ≤ offset) :
    (stage10Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage10Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage11_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_2" else "vto_copy_2") ∨ n ≤ offset) :
    (stage11Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage11Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage12_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage12Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage12Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ offset, left.mem "input0" offset = right.mem "input0" offset) (i : Fin n) :
    (stage0Execution M Bool.false n left).val.mem "vto_copy" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vto_copy" i.val := by
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy" _ _ i.val i.isLt, dense_at n "candidate_vto_copy" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ offset, left.mem "input0" offset = right.mem "input0" offset) (i : Fin n) :
    (stage1Execution M Bool.false n left).val.mem "vto_copy_1" i.val =
      (stage1Execution M Bool.true n right).val.mem "candidate_vto_copy_1" i.val := by
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_1" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0]

theorem stage2_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    ((stage2Execution a b) M Bool.false n left).val.mem "vdiv" i.val =
      ((stage2Execution a b) M Bool.true n right).val.mem "candidate_vdiv" i.val := by
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv" _ _ i.val i.isLt, dense_at n "candidate_vdiv" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage3_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vdiv" i.val = right.mem "candidate_vdiv" i.val) (i : Fin n) :
    (stage3Execution M Bool.false n left).val.mem "vtanh" i.val =
      (stage3Execution M Bool.true n right).val.mem "candidate_vtanh" i.val := by
  simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vtanh" _ _ i.val i.isLt, dense_at n "candidate_vtanh" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage4_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vtanh" i.val = right.mem "candidate_vtanh" i.val) (i : Fin n) :
    ((stage4Execution a b) M Bool.false n left).val.mem "vmul" i.val =
      ((stage4Execution a b) M Bool.true n right).val.mem "candidate_vmul" i.val := by
  simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul" _ _ i.val i.isLt, dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage5_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    (stage5Execution M Bool.false n left).val.mem "vsigmoid" i.val =
      (stage5Execution M Bool.true n right).val.mem "candidate_vsigmoid" i.val := by
  simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsigmoid" _ _ i.val i.isLt, dense_at n "candidate_vsigmoid" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage6_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin n, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin n) :
    (stage6Execution M Bool.false n left).val.mem "vmul_1" i.val =
      (stage6Execution M Bool.true n right).val.mem "candidate_vmul_1" i.val := by
  simp only [stage6Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_1" _ _ i.val i.isLt, dense_at n "candidate_vmul_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i, h1 i]

theorem stage7_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vto_copy_1" i.val = right.mem "candidate_vto_copy_1" i.val) (i : Fin n) :
    ((stage7Execution a b) M Bool.false n left).val.mem "vdiv_1" i.val =
      ((stage7Execution a b) M Bool.true n right).val.mem "candidate_vdiv_1" i.val := by
  simp only [stage7Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv_1" _ _ i.val i.isLt, dense_at n "candidate_vdiv_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage8_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vdiv_1" i.val = right.mem "candidate_vdiv_1" i.val) (i : Fin n) :
    (stage8Execution M Bool.false n left).val.mem "vtanh_1" i.val =
      (stage8Execution M Bool.true n right).val.mem "candidate_vtanh_1" i.val := by
  simp only [stage8Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vtanh_1" _ _ i.val i.isLt, dense_at n "candidate_vtanh_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage9_same (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vtanh_1" i.val = right.mem "candidate_vtanh_1" i.val) (i : Fin n) :
    ((stage9Execution a b) M Bool.false n left).val.mem "vmul_2" i.val =
      ((stage9Execution a b) M Bool.true n right).val.mem "candidate_vmul_2" i.val := by
  simp only [stage9Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_2" _ _ i.val i.isLt, dense_at n "candidate_vmul_2" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage10_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vmul_1" i.val = right.mem "candidate_vmul_1" i.val)
    (h1 : ∀ i : Fin n, left.mem "vmul_2" i.val = right.mem "candidate_vmul_2" i.val) (i : Fin n) :
    (stage10Execution M Bool.false n left).val.mem "vmul_3" i.val =
      (stage10Execution M Bool.true n right).val.mem "candidate_vmul_3" i.val := by
  simp only [stage10Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_3" _ _ i.val i.isLt, dense_at n "candidate_vmul_3" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i, h1 i]

theorem stage11_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vmul_3" i.val = right.mem "candidate_vmul_3" i.val) (i : Fin n) :
    (stage11Execution M Bool.false n left).val.mem "vto_copy_2" i.val =
      (stage11Execution M Bool.true n right).val.mem "candidate_vto_copy_2" i.val := by
  simp only [stage11Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_2" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_2" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

theorem stage12_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right : State α)
    (h0 : ∀ i : Fin n, left.mem "vto_copy_2" i.val = right.mem "candidate_vto_copy_2" i.val) (i : Fin n) :
    (stage12Execution M Bool.false n left).val.mem "out" i.val =
      (stage12Execution M Bool.true n right).val.mem "out" i.val := by
  simp only [stage12Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized n bounded i, h0 i]

structure Trace (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (initial : State α) where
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
  h0 : run M (stage0 candidate n).surfaceBody initial = some s0
  h1 : run M (stage1 candidate n).surfaceBody s0 = some s1
  h2 : run M ((stage2 a b) candidate n).surfaceBody s1 = some s2
  h3 : run M (stage3 candidate n).surfaceBody s2 = some s3
  h4 : run M ((stage4 a b) candidate n).surfaceBody s3 = some s4
  h5 : run M (stage5 candidate n).surfaceBody s4 = some s5
  h6 : run M (stage6 candidate n).surfaceBody s5 = some s6
  h7 : run M ((stage7 a b) candidate n).surfaceBody s6 = some s7
  h8 : run M (stage8 candidate n).surfaceBody s7 = some s8
  h9 : run M ((stage9 a b) candidate n).surfaceBody s8 = some s9
  h10 : run M (stage10 candidate n).surfaceBody s9 = some s10
  h11 : run M (stage11 candidate n).surfaceBody s10 = some s11
  h12 : run M (stage12 candidate n).surfaceBody s11 = some s12

def trace (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (initial : State α) :
    (Trace a b) M candidate n initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate n initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate n s0
  obtain ⟨s2,h2⟩ := (stage2Execution a b) M candidate n s1
  obtain ⟨s3,h3⟩ := stage3Execution M candidate n s2
  obtain ⟨s4,h4⟩ := (stage4Execution a b) M candidate n s3
  obtain ⟨s5,h5⟩ := stage5Execution M candidate n s4
  obtain ⟨s6,h6⟩ := stage6Execution M candidate n s5
  obtain ⟨s7,h7⟩ := (stage7Execution a b) M candidate n s6
  obtain ⟨s8,h8⟩ := stage8Execution M candidate n s7
  obtain ⟨s9,h9⟩ := (stage9Execution a b) M candidate n s8
  obtain ⟨s10,h10⟩ := stage10Execution M candidate n s9
  obtain ⟨s11,h11⟩ := stage11Execution M candidate n s10
  obtain ⟨s12,h12⟩ := stage12Execution M candidate n s11
  exact ⟨s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,h0,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10,h11,h12⟩

theorem trace_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) (t : (Trace a b) M candidate n initial) :
    run M ((source a b) candidate n).surfaceBody initial = some t.s12 := by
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
  exact t.h12

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage0 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage0Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate n s).property)
  rw [eq]
  exact stage0_frame M candidate n s q offset outside

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage1 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage1Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate n s).property)
  rw [eq]
  exact stage1_frame M candidate n s q offset outside

theorem stage2_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M ((stage2 a b) candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage2Execution a b) M candidate n s).val :=
    Option.some.inj (executed.symm.trans ((stage2Execution a b) M candidate n s).property)
  rw [eq]
  exact (stage2_frame a b) M candidate n s q offset outside

theorem stage3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage3 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vtanh" else "vtanh") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage3Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage3Execution M candidate n s).property)
  rw [eq]
  exact stage3_frame M candidate n s q offset outside

theorem stage4_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M ((stage4 a b) candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage4Execution a b) M candidate n s).val :=
    Option.some.inj (executed.symm.trans ((stage4Execution a b) M candidate n s).property)
  rw [eq]
  exact (stage4_frame a b) M candidate n s q offset outside

theorem stage5_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage5 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage5Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage5Execution M candidate n s).property)
  rw [eq]
  exact stage5_frame M candidate n s q offset outside

theorem stage6_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage6 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage6Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage6Execution M candidate n s).property)
  rw [eq]
  exact stage6_frame M candidate n s q offset outside

theorem stage7_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M ((stage7 a b) candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv_1" else "vdiv_1") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage7Execution a b) M candidate n s).val :=
    Option.some.inj (executed.symm.trans ((stage7Execution a b) M candidate n s).property)
  rw [eq]
  exact (stage7_frame a b) M candidate n s q offset outside

theorem stage8_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage8 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vtanh_1" else "vtanh_1") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage8Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage8Execution M candidate n s).property)
  rw [eq]
  exact stage8_frame M candidate n s q offset outside

theorem stage9_frame_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M ((stage9 a b) candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_2" else "vmul_2") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = ((stage9Execution a b) M candidate n s).val :=
    Option.some.inj (executed.symm.trans ((stage9Execution a b) M candidate n s).property)
  rw [eq]
  exact (stage9_frame a b) M candidate n s q offset outside

theorem stage10_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage10 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_3" else "vmul_3") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage10Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage10Execution M candidate n s).property)
  rw [eq]
  exact stage10_frame M candidate n s q offset outside

theorem stage11_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage11 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_2" else "vto_copy_2") ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage11Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage11Execution M candidate n s).property)
  rw [eq]
  exact stage11_frame M candidate n s q offset outside

theorem stage12_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (s t : State α) (executed : run M (stage12 candidate n).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage12Execution M candidate n s).val :=
    Option.some.inj (executed.symm.trans (stage12Execution M candidate n s).property)
  rw [eq]
  exact stage12_frame M candidate n s q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage0 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ offset, left.mem "input0" offset = right.mem "input0" offset) (i : Fin n) :
    lout.mem "vto_copy" i.val = rout.mem "candidate_vto_copy" i.val := by
  have el : lout = (stage0Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false n left).property)
  have er : rout = (stage0Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true n right).property)
  rw [el,er]
  exact stage0_same M n bounded left right h0 i

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage1 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ offset, left.mem "input0" offset = right.mem "input0" offset) (i : Fin n) :
    lout.mem "vto_copy_1" i.val = rout.mem "candidate_vto_copy_1" i.val := by
  have el : lout = (stage1Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false n left).property)
  have er : rout = (stage1Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true n right).property)
  rw [el,er]
  exact stage1_same M n bounded left right h0 i

theorem stage2_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M ((stage2 a b) Bool.false n).surfaceBody left = some lout)
    (re : run M ((stage2 a b) Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    lout.mem "vdiv" i.val = rout.mem "candidate_vdiv" i.val := by
  have el : lout = ((stage2Execution a b) M Bool.false n left).val :=
    Option.some.inj (le.symm.trans ((stage2Execution a b) M Bool.false n left).property)
  have er : rout = ((stage2Execution a b) M Bool.true n right).val :=
    Option.some.inj (re.symm.trans ((stage2Execution a b) M Bool.true n right).property)
  rw [el,er]
  exact (stage2_same a b) M n bounded left right h0 i

theorem stage3_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage3 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage3 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vdiv" i.val = right.mem "candidate_vdiv" i.val) (i : Fin n) :
    lout.mem "vtanh" i.val = rout.mem "candidate_vtanh" i.val := by
  have el : lout = (stage3Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage3Execution M Bool.false n left).property)
  have er : rout = (stage3Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage3Execution M Bool.true n right).property)
  rw [el,er]
  exact stage3_same M n bounded left right h0 i

theorem stage4_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M ((stage4 a b) Bool.false n).surfaceBody left = some lout)
    (re : run M ((stage4 a b) Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vtanh" i.val = right.mem "candidate_vtanh" i.val) (i : Fin n) :
    lout.mem "vmul" i.val = rout.mem "candidate_vmul" i.val := by
  have el : lout = ((stage4Execution a b) M Bool.false n left).val :=
    Option.some.inj (le.symm.trans ((stage4Execution a b) M Bool.false n left).property)
  have er : rout = ((stage4Execution a b) M Bool.true n right).val :=
    Option.some.inj (re.symm.trans ((stage4Execution a b) M Bool.true n right).property)
  rw [el,er]
  exact (stage4_same a b) M n bounded left right h0 i

theorem stage5_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage5 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage5 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    lout.mem "vsigmoid" i.val = rout.mem "candidate_vsigmoid" i.val := by
  have el : lout = (stage5Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage5Execution M Bool.false n left).property)
  have er : rout = (stage5Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage5Execution M Bool.true n right).property)
  rw [el,er]
  exact stage5_same M n bounded left right h0 i

theorem stage6_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage6 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage6 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin n, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin n) :
    lout.mem "vmul_1" i.val = rout.mem "candidate_vmul_1" i.val := by
  have el : lout = (stage6Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage6Execution M Bool.false n left).property)
  have er : rout = (stage6Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage6Execution M Bool.true n right).property)
  rw [el,er]
  exact stage6_same M n bounded left right h0 h1 i

theorem stage7_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M ((stage7 a b) Bool.false n).surfaceBody left = some lout)
    (re : run M ((stage7 a b) Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vto_copy_1" i.val = right.mem "candidate_vto_copy_1" i.val) (i : Fin n) :
    lout.mem "vdiv_1" i.val = rout.mem "candidate_vdiv_1" i.val := by
  have el : lout = ((stage7Execution a b) M Bool.false n left).val :=
    Option.some.inj (le.symm.trans ((stage7Execution a b) M Bool.false n left).property)
  have er : rout = ((stage7Execution a b) M Bool.true n right).val :=
    Option.some.inj (re.symm.trans ((stage7Execution a b) M Bool.true n right).property)
  rw [el,er]
  exact (stage7_same a b) M n bounded left right h0 i

theorem stage8_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage8 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage8 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vdiv_1" i.val = right.mem "candidate_vdiv_1" i.val) (i : Fin n) :
    lout.mem "vtanh_1" i.val = rout.mem "candidate_vtanh_1" i.val := by
  have el : lout = (stage8Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage8Execution M Bool.false n left).property)
  have er : rout = (stage8Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage8Execution M Bool.true n right).property)
  rw [el,er]
  exact stage8_same M n bounded left right h0 i

theorem stage9_same_run (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M ((stage9 a b) Bool.false n).surfaceBody left = some lout)
    (re : run M ((stage9 a b) Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vtanh_1" i.val = right.mem "candidate_vtanh_1" i.val) (i : Fin n) :
    lout.mem "vmul_2" i.val = rout.mem "candidate_vmul_2" i.val := by
  have el : lout = ((stage9Execution a b) M Bool.false n left).val :=
    Option.some.inj (le.symm.trans ((stage9Execution a b) M Bool.false n left).property)
  have er : rout = ((stage9Execution a b) M Bool.true n right).val :=
    Option.some.inj (re.symm.trans ((stage9Execution a b) M Bool.true n right).property)
  rw [el,er]
  exact (stage9_same a b) M n bounded left right h0 i

theorem stage10_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage10 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage10 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vmul_1" i.val = right.mem "candidate_vmul_1" i.val)
    (h1 : ∀ i : Fin n, left.mem "vmul_2" i.val = right.mem "candidate_vmul_2" i.val) (i : Fin n) :
    lout.mem "vmul_3" i.val = rout.mem "candidate_vmul_3" i.val := by
  have el : lout = (stage10Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage10Execution M Bool.false n left).property)
  have er : rout = (stage10Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage10Execution M Bool.true n right).property)
  rw [el,er]
  exact stage10_same M n bounded left right h0 h1 i

theorem stage11_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage11 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage11 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vmul_3" i.val = right.mem "candidate_vmul_3" i.val) (i : Fin n) :
    lout.mem "vto_copy_2" i.val = rout.mem "candidate_vto_copy_2" i.val := by
  have el : lout = (stage11Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage11Execution M Bool.false n left).property)
  have er : rout = (stage11Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage11Execution M Bool.true n right).property)
  rw [el,er]
  exact stage11_same M n bounded left right h0 i

theorem stage12_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (left right lout rout : State α)
    (le : run M (stage12 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage12 Bool.true n).surfaceBody right = some rout)
    (h0 : ∀ i : Fin n, left.mem "vto_copy_2" i.val = right.mem "candidate_vto_copy_2" i.val) (i : Fin n) :
    lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage12Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage12Execution M Bool.false n left).property)
  have er : rout = (stage12Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage12Execution M Bool.true n right).property)
  rw [el,er]
  exact stage12_same M n bounded left right h0 i

theorem trace_same_output (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounded : n ≤ 1572864) (initial : State α)
    (left : (Trace a b) M Bool.false n initial) (right : (Trace a b) M Bool.true n initial) (i : Fin n) :
    left.s12.mem "out" i.val = right.s12.mem "out" i.val := by
  have d0_0 : ∀ offset, initial.mem "input0" offset = initial.mem "input0" offset := by
    intro offset
    rfl
  have v0 : ∀ j : Fin n, left.s0.mem "vto_copy" j.val = right.s0.mem "candidate_vto_copy" j.val := by
    intro j
    exact stage0_same_run M n bounded initial initial left.s0 right.s0 left.h0 right.h0 d0_0 j
  have d1_0 : ∀ offset, left.s0.mem "input0" offset = right.s0.mem "input0" offset := by
    intro offset
    rw [stage0_frame_run M Bool.false n initial left.s0 left.h0 "input0" offset (Or.inl (by decide)),
      stage0_frame_run M Bool.true n initial right.s0 right.h0 "input0" offset (Or.inl (by decide))]
  have v1 : ∀ j : Fin n, left.s1.mem "vto_copy_1" j.val = right.s1.mem "candidate_vto_copy_1" j.val := by
    intro j
    exact stage1_same_run M n bounded left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 d1_0 j
  have d2_0 : ∀ j : Fin n, left.s1.mem "vto_copy" j.val = right.s1.mem "candidate_vto_copy" j.val := by
    intro j
    rw [stage1_frame_run M Bool.false n left.s0 left.s1 left.h1 "vto_copy" j.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true n right.s0 right.s1 right.h1 "candidate_vto_copy" j.val (Or.inl (by decide))]
    exact v0 j
  have v2 : ∀ j : Fin n, left.s2.mem "vdiv" j.val = right.s2.mem "candidate_vdiv" j.val := by
    intro j
    exact (stage2_same_run a b) M n bounded left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 d2_0 j
  have d3_0 : ∀ j : Fin n, left.s2.mem "vdiv" j.val = right.s2.mem "candidate_vdiv" j.val := by
    intro j
    exact v2 j
  have v3 : ∀ j : Fin n, left.s3.mem "vtanh" j.val = right.s3.mem "candidate_vtanh" j.val := by
    intro j
    exact stage3_same_run M n bounded left.s2 right.s2 left.s3 right.s3 left.h3 right.h3 d3_0 j
  have d4_0 : ∀ j : Fin n, left.s3.mem "vtanh" j.val = right.s3.mem "candidate_vtanh" j.val := by
    intro j
    exact v3 j
  have v4 : ∀ j : Fin n, left.s4.mem "vmul" j.val = right.s4.mem "candidate_vmul" j.val := by
    intro j
    exact (stage4_same_run a b) M n bounded left.s3 right.s3 left.s4 right.s4 left.h4 right.h4 d4_0 j
  have d5_0 : ∀ j : Fin n, left.s4.mem "vto_copy" j.val = right.s4.mem "candidate_vto_copy" j.val := by
    intro j
    rw [(stage4_frame_run a b) M Bool.false n left.s3 left.s4 left.h4 "vto_copy" j.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.true n right.s3 right.s4 right.h4 "candidate_vto_copy" j.val (Or.inl (by decide)),
      stage3_frame_run M Bool.false n left.s2 left.s3 left.h3 "vto_copy" j.val (Or.inl (by decide)),
      stage3_frame_run M Bool.true n right.s2 right.s3 right.h3 "candidate_vto_copy" j.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.false n left.s1 left.s2 left.h2 "vto_copy" j.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.true n right.s1 right.s2 right.h2 "candidate_vto_copy" j.val (Or.inl (by decide)),
      stage1_frame_run M Bool.false n left.s0 left.s1 left.h1 "vto_copy" j.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true n right.s0 right.s1 right.h1 "candidate_vto_copy" j.val (Or.inl (by decide))]
    exact v0 j
  have v5 : ∀ j : Fin n, left.s5.mem "vsigmoid" j.val = right.s5.mem "candidate_vsigmoid" j.val := by
    intro j
    exact stage5_same_run M n bounded left.s4 right.s4 left.s5 right.s5 left.h5 right.h5 d5_0 j
  have d6_0 : ∀ j : Fin n, left.s5.mem "vmul" j.val = right.s5.mem "candidate_vmul" j.val := by
    intro j
    rw [stage5_frame_run M Bool.false n left.s4 left.s5 left.h5 "vmul" j.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true n right.s4 right.s5 right.h5 "candidate_vmul" j.val (Or.inl (by decide))]
    exact v4 j
  have d6_1 : ∀ j : Fin n, left.s5.mem "vsigmoid" j.val = right.s5.mem "candidate_vsigmoid" j.val := by
    intro j
    exact v5 j
  have v6 : ∀ j : Fin n, left.s6.mem "vmul_1" j.val = right.s6.mem "candidate_vmul_1" j.val := by
    intro j
    exact stage6_same_run M n bounded left.s5 right.s5 left.s6 right.s6 left.h6 right.h6 d6_0 d6_1 j
  have d7_0 : ∀ j : Fin n, left.s6.mem "vto_copy_1" j.val = right.s6.mem "candidate_vto_copy_1" j.val := by
    intro j
    rw [stage6_frame_run M Bool.false n left.s5 left.s6 left.h6 "vto_copy_1" j.val (Or.inl (by decide)),
      stage6_frame_run M Bool.true n right.s5 right.s6 right.h6 "candidate_vto_copy_1" j.val (Or.inl (by decide)),
      stage5_frame_run M Bool.false n left.s4 left.s5 left.h5 "vto_copy_1" j.val (Or.inl (by decide)),
      stage5_frame_run M Bool.true n right.s4 right.s5 right.h5 "candidate_vto_copy_1" j.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.false n left.s3 left.s4 left.h4 "vto_copy_1" j.val (Or.inl (by decide)),
      (stage4_frame_run a b) M Bool.true n right.s3 right.s4 right.h4 "candidate_vto_copy_1" j.val (Or.inl (by decide)),
      stage3_frame_run M Bool.false n left.s2 left.s3 left.h3 "vto_copy_1" j.val (Or.inl (by decide)),
      stage3_frame_run M Bool.true n right.s2 right.s3 right.h3 "candidate_vto_copy_1" j.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.false n left.s1 left.s2 left.h2 "vto_copy_1" j.val (Or.inl (by decide)),
      (stage2_frame_run a b) M Bool.true n right.s1 right.s2 right.h2 "candidate_vto_copy_1" j.val (Or.inl (by decide))]
    exact v1 j
  have v7 : ∀ j : Fin n, left.s7.mem "vdiv_1" j.val = right.s7.mem "candidate_vdiv_1" j.val := by
    intro j
    exact (stage7_same_run a b) M n bounded left.s6 right.s6 left.s7 right.s7 left.h7 right.h7 d7_0 j
  have d8_0 : ∀ j : Fin n, left.s7.mem "vdiv_1" j.val = right.s7.mem "candidate_vdiv_1" j.val := by
    intro j
    exact v7 j
  have v8 : ∀ j : Fin n, left.s8.mem "vtanh_1" j.val = right.s8.mem "candidate_vtanh_1" j.val := by
    intro j
    exact stage8_same_run M n bounded left.s7 right.s7 left.s8 right.s8 left.h8 right.h8 d8_0 j
  have d9_0 : ∀ j : Fin n, left.s8.mem "vtanh_1" j.val = right.s8.mem "candidate_vtanh_1" j.val := by
    intro j
    exact v8 j
  have v9 : ∀ j : Fin n, left.s9.mem "vmul_2" j.val = right.s9.mem "candidate_vmul_2" j.val := by
    intro j
    exact (stage9_same_run a b) M n bounded left.s8 right.s8 left.s9 right.s9 left.h9 right.h9 d9_0 j
  have d10_0 : ∀ j : Fin n, left.s9.mem "vmul_1" j.val = right.s9.mem "candidate_vmul_1" j.val := by
    intro j
    rw [(stage9_frame_run a b) M Bool.false n left.s8 left.s9 left.h9 "vmul_1" j.val (Or.inl (by decide)),
      (stage9_frame_run a b) M Bool.true n right.s8 right.s9 right.h9 "candidate_vmul_1" j.val (Or.inl (by decide)),
      stage8_frame_run M Bool.false n left.s7 left.s8 left.h8 "vmul_1" j.val (Or.inl (by decide)),
      stage8_frame_run M Bool.true n right.s7 right.s8 right.h8 "candidate_vmul_1" j.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.false n left.s6 left.s7 left.h7 "vmul_1" j.val (Or.inl (by decide)),
      (stage7_frame_run a b) M Bool.true n right.s6 right.s7 right.h7 "candidate_vmul_1" j.val (Or.inl (by decide))]
    exact v6 j
  have d10_1 : ∀ j : Fin n, left.s9.mem "vmul_2" j.val = right.s9.mem "candidate_vmul_2" j.val := by
    intro j
    exact v9 j
  have v10 : ∀ j : Fin n, left.s10.mem "vmul_3" j.val = right.s10.mem "candidate_vmul_3" j.val := by
    intro j
    exact stage10_same_run M n bounded left.s9 right.s9 left.s10 right.s10 left.h10 right.h10 d10_0 d10_1 j
  have d11_0 : ∀ j : Fin n, left.s10.mem "vmul_3" j.val = right.s10.mem "candidate_vmul_3" j.val := by
    intro j
    exact v10 j
  have v11 : ∀ j : Fin n, left.s11.mem "vto_copy_2" j.val = right.s11.mem "candidate_vto_copy_2" j.val := by
    intro j
    exact stage11_same_run M n bounded left.s10 right.s10 left.s11 right.s11 left.h11 right.h11 d11_0 j
  have d12_0 : ∀ j : Fin n, left.s11.mem "vto_copy_2" j.val = right.s11.mem "candidate_vto_copy_2" j.val := by
    intro j
    exact v11 j
  have v12 : ∀ j : Fin n, left.s12.mem "out" j.val = right.s12.mem "out" j.val := by
    intro j
    exact stage12_same_run M n bounded left.s11 right.s11 left.s12 right.s12 left.h12 right.h12 d12_0 j
  exact v12 i

theorem trace_frame (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) (t : (Trace a b) M candidate n initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ n ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ n ≤ offset)
    (h2 : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ n ≤ offset)
    (h3 : q ≠ (if candidate then "candidate_vtanh" else "vtanh") ∨ n ≤ offset)
    (h4 : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset)
    (h5 : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ n ≤ offset)
    (h6 : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ n ≤ offset)
    (h7 : q ≠ (if candidate then "candidate_vdiv_1" else "vdiv_1") ∨ n ≤ offset)
    (h8 : q ≠ (if candidate then "candidate_vtanh_1" else "vtanh_1") ∨ n ≤ offset)
    (h9 : q ≠ (if candidate then "candidate_vmul_2" else "vmul_2") ∨ n ≤ offset)
    (h10 : q ≠ (if candidate then "candidate_vmul_3" else "vmul_3") ∨ n ≤ offset)
    (h11 : q ≠ (if candidate then "candidate_vto_copy_2" else "vto_copy_2") ∨ n ≤ offset)
    (h12 : q ≠ "out" ∨ n ≤ offset)
    : t.s12.mem q offset = initial.mem q offset := by
  rw [stage12_frame_run M candidate n t.s11 t.s12 t.h12 q offset h12,
    stage11_frame_run M candidate n t.s10 t.s11 t.h11 q offset h11,
    stage10_frame_run M candidate n t.s9 t.s10 t.h10 q offset h10,
    (stage9_frame_run a b) M candidate n t.s8 t.s9 t.h9 q offset h9,
    stage8_frame_run M candidate n t.s7 t.s8 t.h8 q offset h8,
    (stage7_frame_run a b) M candidate n t.s6 t.s7 t.h7 q offset h7,
    stage6_frame_run M candidate n t.s5 t.s6 t.h6 q offset h6,
    stage5_frame_run M candidate n t.s4 t.s5 t.h5 q offset h5,
    (stage4_frame_run a b) M candidate n t.s3 t.s4 t.h4 q offset h4,
    stage3_frame_run M candidate n t.s2 t.s3 t.h3 q offset h3,
    (stage2_frame_run a b) M candidate n t.s1 t.s2 t.h2 q offset h2,
    stage1_frame_run M candidate n t.s0 t.s1 t.h1 q offset h1,
    stage0_frame_run M candidate n initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : 3145728 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy")) (s : State α) :
    Safety.traceSafeList M bounds (stage0 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage0, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0
         have hbit : i.val / 786432 % 2 ≤ 1 := by omega
         have hprod : (i.val / 786432 % 2) * n ≤ 1572864 := by
           calc
             _ ≤ 1 * 1572864 := Nat.mul_le_mul hbit bounded
             _ = _ := by decide
         omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : 3145728 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage1 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage1, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0
         have hbit : i.val / 786432 % 2 ≤ 1 := by omega
         have hprod : (i.val / 786432 % 2) * n ≤ 1572864 := by
           calc
             _ ≤ 1 * 1572864 := Nat.mul_le_mul hbit bounded
             _ = _ := by decide
         omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage2_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv" else "vdiv")) (s : State α) :
    Safety.traceSafeList M bounds ((stage2 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage2, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage3_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vdiv" else "vdiv"))
    (hw : n ≤ bounds (if candidate then "candidate_vtanh" else "vtanh")) (s : State α) :
    Safety.traceSafeList M bounds (stage3 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage3, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage4_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vtanh" else "vtanh"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul" else "vmul")) (s : State α) :
    Safety.traceSafeList M bounds ((stage4 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage4, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage5_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (hw : n ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid")) (s : State α) :
    Safety.traceSafeList M bounds (stage5 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage5, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage6_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hr1 : n ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage6 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage6, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hr1
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage7_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv_1" else "vdiv_1")) (s : State α) :
    Safety.traceSafeList M bounds ((stage7 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage7, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage8_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vdiv_1" else "vdiv_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage8 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage8, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage9_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_2" else "vmul_2")) (s : State α) :
    Safety.traceSafeList M bounds ((stage9 a b) candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage9, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage10_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1"))
    (hr1 : n ≤ bounds (if candidate then "candidate_vmul_2" else "vmul_2"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_3" else "vmul_3")) (s : State α) :
    Safety.traceSafeList M bounds (stage10 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage10, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hr1
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage11_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vmul_3" else "vmul_3"))
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_2" else "vto_copy_2")) (s : State α) :
    Safety.traceSafeList M bounds (stage11 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage11, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage12_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (bounded : n ≤ 1572864) (bounds : RegionName → Nat)
    (hr0 : n ≤ bounds (if candidate then "candidate_vto_copy_2" else "vto_copy_2"))
    (hw : n ≤ bounds "out") (s : State α) :
    Safety.traceSafeList M bounds (stage12 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage12, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod,
      normalized n bounded]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | exact Nat.lt_of_lt_of_le i.isLt hr0
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem trace_safe (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (bounded : n ≤ 1572864) (bounds : RegionName → Nat) (hx : 3145728 ≤ bounds "input0")
    (h0 : n ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (h1 : n ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1"))
    (h2 : n ≤ bounds (if candidate then "candidate_vdiv" else "vdiv"))
    (h3 : n ≤ bounds (if candidate then "candidate_vtanh" else "vtanh"))
    (h4 : n ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (h5 : n ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (h6 : n ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1"))
    (h7 : n ≤ bounds (if candidate then "candidate_vdiv_1" else "vdiv_1"))
    (h8 : n ≤ bounds (if candidate then "candidate_vtanh_1" else "vtanh_1"))
    (h9 : n ≤ bounds (if candidate then "candidate_vmul_2" else "vmul_2"))
    (h10 : n ≤ bounds (if candidate then "candidate_vmul_3" else "vmul_3"))
    (h11 : n ≤ bounds (if candidate then "candidate_vto_copy_2" else "vto_copy_2"))
    (h12 : n ≤ bounds "out")
    (initial : State α) (chain : (Trace a b) M candidate n initial) :
    Safety.traceSafeList M bounds ((source a b) candidate n).surfaceBody initial := by
  rw [(source_stages a b)]
  rw [Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate n bounded bounds hx h0 initial, ?_⟩
  intro t0 hrun0
  have e0 : t0 = chain.s0 := Option.some.inj (hrun0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate n bounded bounds hx h1 chain.s0, ?_⟩
  intro t1 hrun1
  have e1 : t1 = chain.s1 := Option.some.inj (hrun1.symm.trans chain.h1)
  subst t1
  rw [Safety.traceSafeList_append]
  refine ⟨(stage2_safe a b) M candidate n bounded bounds h0 h2 chain.s1, ?_⟩
  intro t2 hrun2
  have e2 : t2 = chain.s2 := Option.some.inj (hrun2.symm.trans chain.h2)
  subst t2
  rw [Safety.traceSafeList_append]
  refine ⟨stage3_safe M candidate n bounded bounds h2 h3 chain.s2, ?_⟩
  intro t3 hrun3
  have e3 : t3 = chain.s3 := Option.some.inj (hrun3.symm.trans chain.h3)
  subst t3
  rw [Safety.traceSafeList_append]
  refine ⟨(stage4_safe a b) M candidate n bounded bounds h3 h4 chain.s3, ?_⟩
  intro t4 hrun4
  have e4 : t4 = chain.s4 := Option.some.inj (hrun4.symm.trans chain.h4)
  subst t4
  rw [Safety.traceSafeList_append]
  refine ⟨stage5_safe M candidate n bounded bounds h0 h5 chain.s4, ?_⟩
  intro t5 hrun5
  have e5 : t5 = chain.s5 := Option.some.inj (hrun5.symm.trans chain.h5)
  subst t5
  rw [Safety.traceSafeList_append]
  refine ⟨stage6_safe M candidate n bounded bounds h4 h5 h6 chain.s5, ?_⟩
  intro t6 hrun6
  have e6 : t6 = chain.s6 := Option.some.inj (hrun6.symm.trans chain.h6)
  subst t6
  rw [Safety.traceSafeList_append]
  refine ⟨(stage7_safe a b) M candidate n bounded bounds h1 h7 chain.s6, ?_⟩
  intro t7 hrun7
  have e7 : t7 = chain.s7 := Option.some.inj (hrun7.symm.trans chain.h7)
  subst t7
  rw [Safety.traceSafeList_append]
  refine ⟨stage8_safe M candidate n bounded bounds h7 h8 chain.s7, ?_⟩
  intro t8 hrun8
  have e8 : t8 = chain.s8 := Option.some.inj (hrun8.symm.trans chain.h8)
  subst t8
  rw [Safety.traceSafeList_append]
  refine ⟨(stage9_safe a b) M candidate n bounded bounds h8 h9 chain.s8, ?_⟩
  intro t9 hrun9
  have e9 : t9 = chain.s9 := Option.some.inj (hrun9.symm.trans chain.h9)
  subst t9
  rw [Safety.traceSafeList_append]
  refine ⟨stage10_safe M candidate n bounded bounds h6 h9 h10 chain.s9, ?_⟩
  intro t10 hrun10
  have e10 : t10 = chain.s10 := Option.some.inj (hrun10.symm.trans chain.h10)
  subst t10
  rw [Safety.traceSafeList_append]
  refine ⟨stage11_safe M candidate n bounded bounds h10 h11 chain.s10, ?_⟩
  intro t11 hrun11
  have e11 : t11 = chain.s11 := Option.some.inj (hrun11.symm.trans chain.h11)
  subst t11
  exact stage12_safe M candidate n bounded bounds h11 h12 chain.s11

def io (α : Type) (n : Nat) : ProgramIO α α where
  inputs := [⟨.bf16,[3145728],"input0"⟩]
  outputs := [⟨.bf16,[n],"out"⟩]
  scratch := [
    ⟨.real,[n],"vto_copy"⟩,
    ⟨.real,[n],"vto_copy_1"⟩,
    ⟨.real,[n],"vdiv"⟩,
    ⟨.real,[n],"vtanh"⟩,
    ⟨.real,[n],"vmul"⟩,
    ⟨.real,[n],"vsigmoid"⟩,
    ⟨.real,[n],"vmul_1"⟩,
    ⟨.real,[n],"vdiv_1"⟩,
    ⟨.real,[n],"vtanh_1"⟩,
    ⟨.real,[n],"vmul_2"⟩,
    ⟨.real,[n],"vmul_3"⟩,
    ⟨.bf16,[n],"vto_copy_2"⟩,
    ⟨.real,[n],"candidate_vto_copy"⟩,
    ⟨.real,[n],"candidate_vto_copy_1"⟩,
    ⟨.real,[n],"candidate_vdiv"⟩,
    ⟨.real,[n],"candidate_vtanh"⟩,
    ⟨.real,[n],"candidate_vmul"⟩,
    ⟨.real,[n],"candidate_vsigmoid"⟩,
    ⟨.real,[n],"candidate_vmul_1"⟩,
    ⟨.real,[n],"candidate_vdiv_1"⟩,
    ⟨.real,[n],"candidate_vtanh_1"⟩,
    ⟨.real,[n],"candidate_vmul_2"⟩,
    ⟨.real,[n],"candidate_vmul_3"⟩,
    ⟨.bf16,[n],"candidate_vto_copy_2"⟩]
  buffers := ["input0", "out", "vto_copy", "vto_copy_1", "vdiv", "vtanh", "vmul", "vsigmoid", "vmul_1", "vdiv_1", "vtanh_1", "vmul_2", "vmul_3", "vto_copy_2", "candidate_vto_copy", "candidate_vto_copy_1", "candidate_vdiv", "candidate_vtanh", "candidate_vmul", "candidate_vsigmoid", "candidate_vmul_1", "candidate_vdiv_1", "candidate_vtanh_1", "candidate_vmul_2", "candidate_vmul_3", "candidate_vto_copy_2"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline (a b : ℝ) {α : Type} (M : Algebra α) (candidate : Bool) (n : Nat)
    (allowed : (io α n).Inputs → Prop) :
    ProgramIO.Implementation (io α n) allowed .exactCells where
  schedule := fun _ => [{kernel := (source a b) candidate n, backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Full safe successful typed IO equivalence, retaining every primitive. -/
theorem equivalent (a b : ℝ) {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 1572864)
    (allowed : (io α n).Inputs → Prop) :
    ((pipeline a b) M Bool.false n allowed).Equivalent ((pipeline a b) M Bool.true n allowed) := by
  intro vals _ bounds boundedIO initial _
  change (io α n).InBounds bounds vals at boundedIO
  have hx : 3145728 ≤ bounds "input0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [3145728] (i,PUnit.unit) < bounds "input0" := boundedIO.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : n ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h0 : n ≤ bounds "vto_copy" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vto_copy" := boundedIO.2.2.2 (0 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h1 : n ≤ bounds "vto_copy_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vto_copy_1" := boundedIO.2.2.2 (1 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h2 : n ≤ bounds "vdiv" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vdiv" := boundedIO.2.2.2 (2 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h3 : n ≤ bounds "vtanh" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vtanh" := boundedIO.2.2.2 (3 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h4 : n ≤ bounds "vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vmul" := boundedIO.2.2.2 (4 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h5 : n ≤ bounds "vsigmoid" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vsigmoid" := boundedIO.2.2.2 (5 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h6 : n ≤ bounds "vmul_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vmul_1" := boundedIO.2.2.2 (6 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h7 : n ≤ bounds "vdiv_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vdiv_1" := boundedIO.2.2.2 (7 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h8 : n ≤ bounds "vtanh_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vtanh_1" := boundedIO.2.2.2 (8 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h9 : n ≤ bounds "vmul_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vmul_2" := boundedIO.2.2.2 (9 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h10 : n ≤ bounds "vmul_3" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vmul_3" := boundedIO.2.2.2 (10 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h11 : n ≤ bounds "vto_copy_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "vto_copy_2" := boundedIO.2.2.2 (11 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h12 : n ≤ bounds "candidate_vto_copy" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vto_copy" := boundedIO.2.2.2 (12 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h13 : n ≤ bounds "candidate_vto_copy_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vto_copy_1" := boundedIO.2.2.2 (13 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h14 : n ≤ bounds "candidate_vdiv" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vdiv" := boundedIO.2.2.2 (14 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h15 : n ≤ bounds "candidate_vtanh" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vtanh" := boundedIO.2.2.2 (15 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h16 : n ≤ bounds "candidate_vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vmul" := boundedIO.2.2.2 (16 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h17 : n ≤ bounds "candidate_vsigmoid" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vsigmoid" := boundedIO.2.2.2 (17 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h18 : n ≤ bounds "candidate_vmul_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vmul_1" := boundedIO.2.2.2 (18 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h19 : n ≤ bounds "candidate_vdiv_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vdiv_1" := boundedIO.2.2.2 (19 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h20 : n ≤ bounds "candidate_vtanh_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vtanh_1" := boundedIO.2.2.2 (20 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h21 : n ≤ bounds "candidate_vmul_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vmul_2" := boundedIO.2.2.2 (21 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h22 : n ≤ bounds "candidate_vmul_3" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vmul_3" := boundedIO.2.2.2 (22 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h23 : n ≤ bounds "candidate_vto_copy_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds "candidate_vto_copy_2" := boundedIO.2.2.2 (23 : Fin 24) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := (source a b) Bool.false n, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  let left := (trace a b) M Bool.false n seed
  let right := (trace a b) M Bool.true n seed
  refine ⟨?_, ?_, left.s12, right.s12, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact (trace_safe a b) M Bool.false n bounded bounds hx h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact (trace_safe a b) M Bool.true n bounded bounds hx h12 h13 h14 h15 h16 h17 h18 h19 h20 h21 h22 h23 hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      (trace_run a b) M Bool.false n seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      (trace_run a b) M Bool.true n seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s12.mem "out" (TileShape.linearIndex [n] j)) =
      mapCell id (right.s12.mem "out" (TileShape.linearIndex [n] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) ((trace_same_output a b) M n bounded seed left right j.1)
  · intro q offset outside
    change (io α n).Outside vals q offset at outside
    have oy := outside_of_lanes (n := n) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := n) q "vto_copy" offset fun i => by
      have h : q ≠ "vto_copy" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (0 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := n) q "vto_copy_1" offset fun i => by
      have h : q ≠ "vto_copy_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (1 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := n) q "vdiv" offset fun i => by
      have h : q ≠ "vdiv" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (2 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := n) q "vtanh" offset fun i => by
      have h : q ≠ "vtanh" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (3 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o4 := outside_of_lanes (n := n) q "vmul" offset fun i => by
      have h : q ≠ "vmul" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (4 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o5 := outside_of_lanes (n := n) q "vsigmoid" offset fun i => by
      have h : q ≠ "vsigmoid" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (5 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o6 := outside_of_lanes (n := n) q "vmul_1" offset fun i => by
      have h : q ≠ "vmul_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (6 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o7 := outside_of_lanes (n := n) q "vdiv_1" offset fun i => by
      have h : q ≠ "vdiv_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (7 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o8 := outside_of_lanes (n := n) q "vtanh_1" offset fun i => by
      have h : q ≠ "vtanh_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (8 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o9 := outside_of_lanes (n := n) q "vmul_2" offset fun i => by
      have h : q ≠ "vmul_2" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (9 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o10 := outside_of_lanes (n := n) q "vmul_3" offset fun i => by
      have h : q ≠ "vmul_3" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (10 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o11 := outside_of_lanes (n := n) q "vto_copy_2" offset fun i => by
      have h : q ≠ "vto_copy_2" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (11 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact ((trace_frame a b) M Bool.false n seed left q offset o0 o1 o2 o3 o4 o5 o6 o7 o8 o9 o10 o11 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α n).Outside vals q offset at outside
    have oy := outside_of_lanes (n := n) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o12 := outside_of_lanes (n := n) q "candidate_vto_copy" offset fun i => by
      have h : q ≠ "candidate_vto_copy" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (12 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o13 := outside_of_lanes (n := n) q "candidate_vto_copy_1" offset fun i => by
      have h : q ≠ "candidate_vto_copy_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (13 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o14 := outside_of_lanes (n := n) q "candidate_vdiv" offset fun i => by
      have h : q ≠ "candidate_vdiv" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (14 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o15 := outside_of_lanes (n := n) q "candidate_vtanh" offset fun i => by
      have h : q ≠ "candidate_vtanh" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (15 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o16 := outside_of_lanes (n := n) q "candidate_vmul" offset fun i => by
      have h : q ≠ "candidate_vmul" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (16 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o17 := outside_of_lanes (n := n) q "candidate_vsigmoid" offset fun i => by
      have h : q ≠ "candidate_vsigmoid" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (17 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o18 := outside_of_lanes (n := n) q "candidate_vmul_1" offset fun i => by
      have h : q ≠ "candidate_vmul_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (18 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o19 := outside_of_lanes (n := n) q "candidate_vdiv_1" offset fun i => by
      have h : q ≠ "candidate_vdiv_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (19 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o20 := outside_of_lanes (n := n) q "candidate_vtanh_1" offset fun i => by
      have h : q ≠ "candidate_vtanh_1" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (20 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o21 := outside_of_lanes (n := n) q "candidate_vmul_2" offset fun i => by
      have h : q ≠ "candidate_vmul_2" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (21 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o22 := outside_of_lanes (n := n) q "candidate_vmul_3" offset fun i => by
      have h : q ≠ "candidate_vmul_3" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (22 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o23 := outside_of_lanes (n := n) q "candidate_vto_copy_2" offset fun i => by
      have h : q ≠ "candidate_vto_copy_2" ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (23 : Fin 24) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact ((trace_frame a b) M Bool.true n seed right q offset o12 o13 o14 o15 o16 o17 o18 o19 o20 o21 o22 o23 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.SiTUForwardFamily
