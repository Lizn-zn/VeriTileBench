import bench.support.FP.PointwiseScratch
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

/-! Complete execution equivalence of the unchanged pointwise memory graph.
Each source stage is copied verbatim. The source decomposition, every read
address, complete output and finite exterior frame are proved in Lean. -/
namespace VeriTile.Triton.FP.HCPostForward
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let input1_ptr : RegionName := "input1"
  let input2_ptr : RegionName := "input2"
  let out_ptr : RegionName := "out"
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  let vto_copy_2_ptr : RegionName := if candidate then "candidate_vto_copy_2" else "vto_copy_2"
  triton {
    r0_z = tl.arange($(16777216))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(8388608)) % $(2)) * $(8388608)) + (((r0_z / $(2048)) % $(4096)) * $(2048)) + (r0_z % $(2048))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(16777216)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(67108864))
    r1_value = tl.load($(input1_ptr) + ((((r1_z / $(33554432)) % $(2)) * $(33554432)) + (((r1_z / $(8192)) % $(4096)) * $(8192)) + (((r1_z / $(2048)) % $(4)) * $(2048)) + (r1_z % $(2048))), dtype=tl.bfloat16)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(67108864)])
    tl.store($(vto_copy_1_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(67108864))
    r2_value = (tl.load($(input2_ptr) + ((((r2_z / $(33554432)) % $(2)) * $(16384)) + (((r2_z / $(8192)) % $(4096)) * $(4)) + ((r2_z / $(2048)) % $(4))), dtype=tl.float32) * tl.load($(vto_copy_ptr) + ((((r2_z / $(33554432)) % $(2)) * $(8388608)) + (((r2_z / $(8192)) % $(4096)) * $(2048)) + (r2_z % $(2048))), dtype=tl.float32))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(67108864)])
    tl.store($(vmul_ptr) + r2_z, r2_value)
    r3_z = tl.arange($(67108864))
    r3_value = (tl.load($(vmul_ptr) + ((((r3_z / $(33554432)) % $(2)) * $(33554432)) + (((r3_z / $(8192)) % $(4096)) * $(8192)) + (((r3_z / $(2048)) % $(4)) * $(2048)) + (r3_z % $(2048))), dtype=tl.float32) + tl.load($(vto_copy_1_ptr) + ((((r3_z / $(33554432)) % $(2)) * $(33554432)) + (((r3_z / $(8192)) % $(4096)) * $(8192)) + (((r3_z / $(2048)) % $(4)) * $(2048)) + (r3_z % $(2048))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(67108864)])
    tl.store($(vadd_ptr) + r3_z, r3_value)
    r4_z = tl.arange($(67108864))
    r4_value = tl.load($(vadd_ptr) + ((((r4_z / $(33554432)) % $(2)) * $(33554432)) + (((r4_z / $(8192)) % $(4096)) * $(8192)) + (((r4_z / $(2048)) % $(4)) * $(2048)) + (r4_z % $(2048))), dtype=tl.float32)
    r4_value = r4_value.to(tl.bfloat16)
    r4_value = tl.broadcast_to(r4_value, [$(67108864)])
    tl.store($(vto_copy_2_ptr) + r4_z, r4_value)
    z = tl.arange($(67108864))
    value = tl.load($(vto_copy_2_ptr) + ((((z / $(33554432)) % $(2)) * $(33554432)) + (((z / $(8192)) % $(4096)) * $(8192)) + (((z / $(2048)) % $(4)) * $(2048)) + (z % $(2048))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(67108864)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(8388608)) % $(2)) * $(8388608)) + (((r0_z / $(2048)) % $(4096)) * $(2048)) + (r0_z % $(2048))), dtype=tl.bfloat16)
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
  let input1_ptr : RegionName := "input1"
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  triton {
    r1_z = tl.arange($(n))
    r1_value = tl.load($(input1_ptr) + ((((r1_z / $(33554432)) % $(2)) * $(33554432)) + (((r1_z / $(8192)) % $(4096)) * $(8192)) + (((r1_z / $(2048)) % $(4)) * $(2048)) + (r1_z % $(2048))), dtype=tl.bfloat16)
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

def stage2 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input2_ptr : RegionName := "input2"
  let vto_copy_ptr : RegionName := if candidate then "candidate_vto_copy" else "vto_copy"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  triton {
    r2_z = tl.arange($(n))
    r2_value = (tl.load($(input2_ptr) + ((((r2_z / $(33554432)) % $(2)) * $(16384)) + (((r2_z / $(8192)) % $(4096)) * $(4)) + ((r2_z / $(2048)) % $(4))), dtype=tl.float32) * tl.load($(vto_copy_ptr) + ((((r2_z / $(33554432)) % $(2)) * $(8388608)) + (((r2_z / $(8192)) % $(4096)) * $(2048)) + (r2_z % $(2048))), dtype=tl.float32))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vmul_ptr) + r2_z, r2_value)
  }

def stage2Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage2 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage2, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage3 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := if candidate then "candidate_vto_copy_1" else "vto_copy_1"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  triton {
    r3_z = tl.arange($(n))
    r3_value = (tl.load($(vmul_ptr) + ((((r3_z / $(33554432)) % $(2)) * $(33554432)) + (((r3_z / $(8192)) % $(4096)) * $(8192)) + (((r3_z / $(2048)) % $(4)) * $(2048)) + (r3_z % $(2048))), dtype=tl.float32) + tl.load($(vto_copy_1_ptr) + ((((r3_z / $(33554432)) % $(2)) * $(33554432)) + (((r3_z / $(8192)) % $(4096)) * $(8192)) + (((r3_z / $(2048)) % $(4)) * $(2048)) + (r3_z % $(2048))), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vadd_ptr) + r3_z, r3_value)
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

def stage4 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  let vto_copy_2_ptr : RegionName := if candidate then "candidate_vto_copy_2" else "vto_copy_2"
  triton {
    r4_z = tl.arange($(n))
    r4_value = tl.load($(vadd_ptr) + ((((r4_z / $(33554432)) % $(2)) * $(33554432)) + (((r4_z / $(8192)) % $(4096)) * $(8192)) + (((r4_z / $(2048)) % $(4)) * $(2048)) + (r4_z % $(2048))), dtype=tl.float32)
    r4_value = r4_value.to(tl.bfloat16)
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(vto_copy_2_ptr) + r4_z, r4_value)
  }

def stage4Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage4 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage4, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage5 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vto_copy_2_ptr : RegionName := if candidate then "candidate_vto_copy_2" else "vto_copy_2"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vto_copy_2_ptr) + ((((z / $(33554432)) % $(2)) * $(33554432)) + (((z / $(8192)) % $(4096)) * $(8192)) + (((z / $(2048)) % $(4)) * $(2048)) + (z % $(2048))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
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

/-- Every complete source statement occurs in the decomposition. -/
theorem source_stages (candidate : Bool) :
    (source candidate).surfaceBody =
      (stage0 candidate 16777216).surfaceBody ++ ((stage1 candidate 67108864).surfaceBody ++ ((stage2 candidate 67108864).surfaceBody ++ ((stage3 candidate 67108864).surfaceBody ++ ((stage4 candidate 67108864).surfaceBody ++ ((stage5 candidate 67108864).surfaceBody))))) := by rfl

alias read_bound_0_0 := VeriTile.Bench.Lemmas.IndexBounds.hcpost_flat

alias read_bound_lt_67108864 := VeriTile.Bench.Lemmas.IndexBounds.hcpost_wide

alias read_bound_2_0 := VeriTile.Bench.Lemmas.IndexBounds.hcpost_wide_to_post

alias read_bound_2_1 := VeriTile.Bench.Lemmas.IndexBounds.hcpost_wide_to_flat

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

theorem stage2_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    (stage2Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage3_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ n ≤ offset) :
    (stage3Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage4_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vto_copy_2" else "vto_copy_2") ∨ n ≤ offset) :
    (stage4Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage5_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage5Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 16777216)
    (left right : State α)
    (h0 : ∀ i : Fin 16777216, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin n) :
    (stage0Execution M Bool.false n left).val.mem "vto_copy" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vto_copy" i.val := by
  have r0 : left.mem "input0" (((((i.val / 8388608) % 2) * 8388608) + (((i.val / 2048) % 4096) * 2048) + (i.val % 2048))) = right.mem "input0" (((((i.val / 8388608) % 2) * 8388608) + (((i.val / 2048) % 4096) * 2048) + (i.val % 2048))) := h0 ⟨_, read_bound_0_0 n bounded i⟩
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy" _ _ i.val i.isLt, dense_at n "candidate_vto_copy" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 67108864)
    (left right : State α)
    (h0 : ∀ i : Fin 67108864, left.mem "input1" i.val = right.mem "input1" i.val) (i : Fin n) :
    (stage1Execution M Bool.false n left).val.mem "vto_copy_1" i.val =
      (stage1Execution M Bool.true n right).val.mem "candidate_vto_copy_1" i.val := by
  have r0 : left.mem "input1" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) = right.mem "input1" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) := h0 ⟨_, read_bound_lt_67108864 n bounded i⟩
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_1" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage2_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 67108864)
    (left right : State α)
    (h0 : ∀ i : Fin 32768, left.mem "input2" i.val = right.mem "input2" i.val)
    (h1 : ∀ i : Fin 16777216, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin n) :
    (stage2Execution M Bool.false n left).val.mem "vmul" i.val =
      (stage2Execution M Bool.true n right).val.mem "candidate_vmul" i.val := by
  have r0 : left.mem "input2" (((((i.val / 33554432) % 2) * 16384) + (((i.val / 8192) % 4096) * 4) + ((i.val / 2048) % 4))) = right.mem "input2" (((((i.val / 33554432) % 2) * 16384) + (((i.val / 8192) % 4096) * 4) + ((i.val / 2048) % 4))) := h0 ⟨_, read_bound_2_0 n bounded i⟩
  have r1 : left.mem "vto_copy" (((((i.val / 33554432) % 2) * 8388608) + (((i.val / 8192) % 4096) * 2048) + (i.val % 2048))) = right.mem "candidate_vto_copy" (((((i.val / 33554432) % 2) * 8388608) + (((i.val / 8192) % 4096) * 2048) + (i.val % 2048))) := h1 ⟨_, read_bound_2_1 n bounded i⟩
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul" _ _ i.val i.isLt, dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage3_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 67108864)
    (left right : State α)
    (h0 : ∀ i : Fin 67108864, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin 67108864, left.mem "vto_copy_1" i.val = right.mem "candidate_vto_copy_1" i.val) (i : Fin n) :
    (stage3Execution M Bool.false n left).val.mem "vadd" i.val =
      (stage3Execution M Bool.true n right).val.mem "candidate_vadd" i.val := by
  have r0 : left.mem "vmul" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) = right.mem "candidate_vmul" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) := h0 ⟨_, read_bound_lt_67108864 n bounded i⟩
  have r1 : left.mem "vto_copy_1" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) = right.mem "candidate_vto_copy_1" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) := h1 ⟨_, read_bound_lt_67108864 n bounded i⟩
  simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vadd" _ _ i.val i.isLt, dense_at n "candidate_vadd" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage4_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 67108864)
    (left right : State α)
    (h0 : ∀ i : Fin 67108864, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin n) :
    (stage4Execution M Bool.false n left).val.mem "vto_copy_2" i.val =
      (stage4Execution M Bool.true n right).val.mem "candidate_vto_copy_2" i.val := by
  have r0 : left.mem "vadd" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) = right.mem "candidate_vadd" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) := h0 ⟨_, read_bound_lt_67108864 n bounded i⟩
  simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vto_copy_2" _ _ i.val i.isLt, dense_at n "candidate_vto_copy_2" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage5_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 67108864)
    (left right : State α)
    (h0 : ∀ i : Fin 67108864, left.mem "vto_copy_2" i.val = right.mem "candidate_vto_copy_2" i.val) (i : Fin n) :
    (stage5Execution M Bool.false n left).val.mem "out" i.val =
      (stage5Execution M Bool.true n right).val.mem "out" i.val := by
  have r0 : left.mem "vto_copy_2" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) = right.mem "candidate_vto_copy_2" (((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048))) := h0 ⟨_, read_bound_lt_67108864 n bounded i⟩
  simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  s3 : State α
  s4 : State α
  s5 : State α
  h0 : run M (stage0 candidate 16777216).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 67108864).surfaceBody s0 = some s1
  h2 : run M (stage2 candidate 67108864).surfaceBody s1 = some s2
  h3 : run M (stage3 candidate 67108864).surfaceBody s2 = some s3
  h4 : run M (stage4 candidate 67108864).surfaceBody s3 = some s4
  h5 : run M (stage5 candidate 67108864).surfaceBody s4 = some s5

def trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) : Trace M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 16777216 initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 67108864 s0
  obtain ⟨s2,h2⟩ := stage2Execution M candidate 67108864 s1
  obtain ⟨s3,h3⟩ := stage3Execution M candidate 67108864 s2
  obtain ⟨s4,h4⟩ := stage4Execution M candidate 67108864 s3
  obtain ⟨s5,h5⟩ := stage5Execution M candidate 67108864 s4
  exact ⟨s0,s1,s2,s3,s4,s5,h0,h1,h2,h3,h4,h5⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) :
    run M (source candidate).surfaceBody initial = some t.s5 := by
  rw [source_stages]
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
  exact t.h5

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage0 candidate 16777216).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ 16777216 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage0Execution M candidate 16777216 s).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate 16777216 s).property)
  rw [eq]
  exact stage0_frame M candidate 16777216 s q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false 16777216).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true 16777216).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 16777216, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin 16777216) :
    lout.mem "vto_copy" i.val = rout.mem "candidate_vto_copy" i.val := by
  have el : lout = (stage0Execution M Bool.false 16777216 left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false 16777216 left).property)
  have er : rout = (stage0Execution M Bool.true 16777216 right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true 16777216 right).property)
  rw [el,er]
  exact stage0_same M 16777216 (by decide) left right h0 i

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage1 candidate 67108864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ 67108864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage1Execution M candidate 67108864 s).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate 67108864 s).property)
  rw [eq]
  exact stage1_frame M candidate 67108864 s q offset outside

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false 67108864).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true 67108864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 67108864, left.mem "input1" i.val = right.mem "input1" i.val) (i : Fin 67108864) :
    lout.mem "vto_copy_1" i.val = rout.mem "candidate_vto_copy_1" i.val := by
  have el : lout = (stage1Execution M Bool.false 67108864 left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false 67108864 left).property)
  have er : rout = (stage1Execution M Bool.true 67108864 right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true 67108864 right).property)
  rw [el,er]
  exact stage1_same M 67108864 (by decide) left right h0 i

theorem stage2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage2 candidate 67108864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 67108864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage2Execution M candidate 67108864 s).val :=
    Option.some.inj (executed.symm.trans (stage2Execution M candidate 67108864 s).property)
  rw [eq]
  exact stage2_frame M candidate 67108864 s q offset outside

theorem stage2_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage2 Bool.false 67108864).surfaceBody left = some lout)
    (re : run M (stage2 Bool.true 67108864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 32768, left.mem "input2" i.val = right.mem "input2" i.val)
    (h1 : ∀ i : Fin 16777216, left.mem "vto_copy" i.val = right.mem "candidate_vto_copy" i.val) (i : Fin 67108864) :
    lout.mem "vmul" i.val = rout.mem "candidate_vmul" i.val := by
  have el : lout = (stage2Execution M Bool.false 67108864 left).val :=
    Option.some.inj (le.symm.trans (stage2Execution M Bool.false 67108864 left).property)
  have er : rout = (stage2Execution M Bool.true 67108864 right).val :=
    Option.some.inj (re.symm.trans (stage2Execution M Bool.true 67108864 right).property)
  rw [el,er]
  exact stage2_same M 67108864 (by decide) left right h0 h1 i

theorem stage3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage3 candidate 67108864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 67108864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage3Execution M candidate 67108864 s).val :=
    Option.some.inj (executed.symm.trans (stage3Execution M candidate 67108864 s).property)
  rw [eq]
  exact stage3_frame M candidate 67108864 s q offset outside

theorem stage3_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage3 Bool.false 67108864).surfaceBody left = some lout)
    (re : run M (stage3 Bool.true 67108864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 67108864, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin 67108864, left.mem "vto_copy_1" i.val = right.mem "candidate_vto_copy_1" i.val) (i : Fin 67108864) :
    lout.mem "vadd" i.val = rout.mem "candidate_vadd" i.val := by
  have el : lout = (stage3Execution M Bool.false 67108864 left).val :=
    Option.some.inj (le.symm.trans (stage3Execution M Bool.false 67108864 left).property)
  have er : rout = (stage3Execution M Bool.true 67108864 right).val :=
    Option.some.inj (re.symm.trans (stage3Execution M Bool.true 67108864 right).property)
  rw [el,er]
  exact stage3_same M 67108864 (by decide) left right h0 h1 i

theorem stage4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage4 candidate 67108864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vto_copy_2" else "vto_copy_2") ∨ 67108864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage4Execution M candidate 67108864 s).val :=
    Option.some.inj (executed.symm.trans (stage4Execution M candidate 67108864 s).property)
  rw [eq]
  exact stage4_frame M candidate 67108864 s q offset outside

theorem stage4_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage4 Bool.false 67108864).surfaceBody left = some lout)
    (re : run M (stage4 Bool.true 67108864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 67108864, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin 67108864) :
    lout.mem "vto_copy_2" i.val = rout.mem "candidate_vto_copy_2" i.val := by
  have el : lout = (stage4Execution M Bool.false 67108864 left).val :=
    Option.some.inj (le.symm.trans (stage4Execution M Bool.false 67108864 left).property)
  have er : rout = (stage4Execution M Bool.true 67108864 right).val :=
    Option.some.inj (re.symm.trans (stage4Execution M Bool.true 67108864 right).property)
  rw [el,er]
  exact stage4_same M 67108864 (by decide) left right h0 i

theorem stage5_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage5 candidate 67108864).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ 67108864 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage5Execution M candidate 67108864 s).val :=
    Option.some.inj (executed.symm.trans (stage5Execution M candidate 67108864 s).property)
  rw [eq]
  exact stage5_frame M candidate 67108864 s q offset outside

theorem stage5_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage5 Bool.false 67108864).surfaceBody left = some lout)
    (re : run M (stage5 Bool.true 67108864).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 67108864, left.mem "vto_copy_2" i.val = right.mem "candidate_vto_copy_2" i.val) (i : Fin 67108864) :
    lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage5Execution M Bool.false 67108864 left).val :=
    Option.some.inj (le.symm.trans (stage5Execution M Bool.false 67108864 left).property)
  have er : rout = (stage5Execution M Bool.true 67108864 right).val :=
    Option.some.inj (re.symm.trans (stage5Execution M Bool.true 67108864 right).property)
  rw [el,er]
  exact stage5_same M 67108864 (by decide) left right h0 i

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α)
    (initial : State α) (left : Trace M Bool.false initial) (right : Trace M Bool.true initial) (i : Fin 67108864) :
    left.s5.mem "out" i.val = right.s5.mem "out" i.val := by
  have d0_0 : ∀ k : Fin 16777216, initial.mem "input0" k.val = initial.mem "input0" k.val := by
    intro k
    try rfl
  have v0 : ∀ k : Fin 16777216, left.s0.mem "vto_copy" k.val = right.s0.mem "candidate_vto_copy" k.val := by
    intro k
    exact stage0_same_run M initial initial left.s0 right.s0 left.h0 right.h0 d0_0 k
  have d1_0 : ∀ k : Fin 67108864, left.s0.mem "input1" k.val = right.s0.mem "input1" k.val := by
    intro k
    rw [stage0_frame_run M Bool.false initial left.s0 left.h0 "input1" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.true initial right.s0 right.h0 "input1" k.val (Or.inl (by decide))]
    try rfl
  have v1 : ∀ k : Fin 67108864, left.s1.mem "vto_copy_1" k.val = right.s1.mem "candidate_vto_copy_1" k.val := by
    intro k
    exact stage1_same_run M left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 d1_0 k
  have d2_0 : ∀ k : Fin 32768, left.s1.mem "input2" k.val = right.s1.mem "input2" k.val := by
    intro k
    rw [stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "input2" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "input2" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.false initial left.s0 left.h0 "input2" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.true initial right.s0 right.h0 "input2" k.val (Or.inl (by decide))]
    try rfl
  have d2_1 : ∀ k : Fin 16777216, left.s1.mem "vto_copy" k.val = right.s1.mem "candidate_vto_copy" k.val := by
    intro k
    rw [stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "vto_copy" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "candidate_vto_copy" k.val (Or.inl (by decide))]
    exact v0 k
  have v2 : ∀ k : Fin 67108864, left.s2.mem "vmul" k.val = right.s2.mem "candidate_vmul" k.val := by
    intro k
    exact stage2_same_run M left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 d2_0 d2_1 k
  have d3_0 : ∀ k : Fin 67108864, left.s2.mem "vmul" k.val = right.s2.mem "candidate_vmul" k.val := by
    intro k
    exact v2 k
  have d3_1 : ∀ k : Fin 67108864, left.s2.mem "vto_copy_1" k.val = right.s2.mem "candidate_vto_copy_1" k.val := by
    intro k
    rw [stage2_frame_run M Bool.false left.s1 left.s2 left.h2 "vto_copy_1" k.val (Or.inl (by decide)),
      stage2_frame_run M Bool.true right.s1 right.s2 right.h2 "candidate_vto_copy_1" k.val (Or.inl (by decide))]
    exact v1 k
  have v3 : ∀ k : Fin 67108864, left.s3.mem "vadd" k.val = right.s3.mem "candidate_vadd" k.val := by
    intro k
    exact stage3_same_run M left.s2 right.s2 left.s3 right.s3 left.h3 right.h3 d3_0 d3_1 k
  have d4_0 : ∀ k : Fin 67108864, left.s3.mem "vadd" k.val = right.s3.mem "candidate_vadd" k.val := by
    intro k
    exact v3 k
  have v4 : ∀ k : Fin 67108864, left.s4.mem "vto_copy_2" k.val = right.s4.mem "candidate_vto_copy_2" k.val := by
    intro k
    exact stage4_same_run M left.s3 right.s3 left.s4 right.s4 left.h4 right.h4 d4_0 k
  have d5_0 : ∀ k : Fin 67108864, left.s4.mem "vto_copy_2" k.val = right.s4.mem "candidate_vto_copy_2" k.val := by
    intro k
    exact v4 k
  have v5 : ∀ k : Fin 67108864, left.s5.mem "out" k.val = right.s5.mem "out" k.val := by
    intro k
    exact stage5_same_run M left.s4 right.s4 left.s5 right.s5 left.h5 right.h5 d5_0 k
  exact v5 i

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vto_copy" else "vto_copy") ∨ 16777216 ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vto_copy_1" else "vto_copy_1") ∨ 67108864 ≤ offset)
    (h2 : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 67108864 ≤ offset)
    (h3 : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 67108864 ≤ offset)
    (h4 : q ≠ (if candidate then "candidate_vto_copy_2" else "vto_copy_2") ∨ 67108864 ≤ offset)
    (h5 : q ≠ "out" ∨ 67108864 ≤ offset)
    : t.s5.mem q offset = initial.mem q offset := by
  rw [stage5_frame_run M candidate t.s4 t.s5 t.h5 q offset h5,
    stage4_frame_run M candidate t.s3 t.s4 t.h4 q offset h4,
    stage3_frame_run M candidate t.s2 t.s3 t.h3 q offset h3,
    stage2_frame_run M candidate t.s1 t.s2 t.h2 q offset h2,
    stage1_frame_run M candidate t.s0 t.s1 t.h1 q offset h1,
    stage0_frame_run M candidate initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 16777216)
    (bounds : RegionName → Nat)
    (hr0 : 16777216 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy")) (s : State α) :
    Safety.traceSafeList M bounds (stage0 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage0, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 67108864)
    (bounds : RegionName → Nat)
    (hr0 : 67108864 ≤ bounds "input1")
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1")) (s : State α) :
    Safety.traceSafeList M bounds (stage1 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage1, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage2_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 67108864)
    (bounds : RegionName → Nat)
    (hr0 : 32768 ≤ bounds "input2")
    (hr1 : 16777216 ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul" else "vmul")) (s : State α) :
    Safety.traceSafeList M bounds (stage2 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage2, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage3_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 67108864)
    (bounds : RegionName → Nat)
    (hr0 : 67108864 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hr1 : 67108864 ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vadd" else "vadd")) (s : State α) :
    Safety.traceSafeList M bounds (stage3 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage3, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage4_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 67108864)
    (bounds : RegionName → Nat)
    (hr0 : 67108864 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (hw : n ≤ bounds (if candidate then "candidate_vto_copy_2" else "vto_copy_2")) (s : State α) :
    Safety.traceSafeList M bounds (stage4 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage4, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage5_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 67108864)
    (bounds : RegionName → Nat)
    (hr0 : 67108864 ≤ bounds (if candidate then "candidate_vto_copy_2" else "vto_copy_2"))
    (hw : n ≤ bounds "out") (s : State α) :
    Safety.traceSafeList M bounds (stage5 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage5, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (bounds : RegionName → Nat)
    (hx0 : 16777216 ≤ bounds "input0")
    (hx1 : 67108864 ≤ bounds "input1")
    (hx2 : 32768 ≤ bounds "input2")
    (h0 : 16777216 ≤ bounds (if candidate then "candidate_vto_copy" else "vto_copy"))
    (h1 : 67108864 ≤ bounds (if candidate then "candidate_vto_copy_1" else "vto_copy_1"))
    (h2 : 67108864 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (h3 : 67108864 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (h4 : 67108864 ≤ bounds (if candidate then "candidate_vto_copy_2" else "vto_copy_2"))
    (h5 : 67108864 ≤ bounds "out")
    (initial : State α) (chain : Trace M candidate initial) :
    Safety.traceSafeList M bounds (source candidate).surfaceBody initial := by
  rw [source_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 16777216 (by decide) bounds hx0 h0 initial, ?_⟩
  intro t0 hrun0
  have e0 : t0 = chain.s0 := Option.some.inj (hrun0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate 67108864 (by decide) bounds hx1 h1 chain.s0, ?_⟩
  intro t1 hrun1
  have e1 : t1 = chain.s1 := Option.some.inj (hrun1.symm.trans chain.h1)
  subst t1
  rw [Safety.traceSafeList_append]
  refine ⟨stage2_safe M candidate 67108864 (by decide) bounds hx2 h0 h2 chain.s1, ?_⟩
  intro t2 hrun2
  have e2 : t2 = chain.s2 := Option.some.inj (hrun2.symm.trans chain.h2)
  subst t2
  rw [Safety.traceSafeList_append]
  refine ⟨stage3_safe M candidate 67108864 (by decide) bounds h2 h1 h3 chain.s2, ?_⟩
  intro t3 hrun3
  have e3 : t3 = chain.s3 := Option.some.inj (hrun3.symm.trans chain.h3)
  subst t3
  rw [Safety.traceSafeList_append]
  refine ⟨stage4_safe M candidate 67108864 (by decide) bounds h3 h4 chain.s3, ?_⟩
  intro t4 hrun4
  have e4 : t4 = chain.s4 := Option.some.inj (hrun4.symm.trans chain.h4)
  subst t4
  exact stage5_safe M candidate 67108864 (by decide) bounds h4 h5 chain.s4

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[16777216],"input0"⟩, ⟨.bf16,[67108864],"input1"⟩, ⟨.real,[32768],"input2"⟩]
  outputs := [⟨.bf16,[67108864],"out"⟩]
  scratch := [⟨.real,[16777216],"vto_copy"⟩,
    ⟨.real,[67108864],"vto_copy_1"⟩,
    ⟨.real,[67108864],"vmul"⟩,
    ⟨.real,[67108864],"vadd"⟩,
    ⟨.bf16,[67108864],"vto_copy_2"⟩,
    ⟨.real,[16777216],"candidate_vto_copy"⟩,
    ⟨.real,[67108864],"candidate_vto_copy_1"⟩,
    ⟨.real,[67108864],"candidate_vmul"⟩,
    ⟨.real,[67108864],"candidate_vadd"⟩,
    ⟨.bf16,[67108864],"candidate_vto_copy_2"⟩]
  buffers := ["input0", "input1", "input2", "out", "vto_copy", "vto_copy_1", "vmul", "vadd", "vto_copy_2", "candidate_vto_copy", "candidate_vto_copy_1", "candidate_vmul", "candidate_vadd", "candidate_vto_copy_2"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline {α : Type} (M : Algebra α) (candidate : Bool)
    (allowed : (io α).Inputs → Prop) :
    ProgramIO.Implementation (io α) allowed .exactCells where
  schedule := fun _ => [{kernel := source candidate, backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Complete safe successful typed IO equivalence of the actual source graph. -/
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α)
    (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) := by
  intro vals _ bounds boundedIO initial _
  change (io α).InBounds bounds vals at boundedIO
  have hx0 : 16777216 ≤ bounds "input0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [16777216] (i,PUnit.unit) < bounds "input0" := boundedIO.2.1 (0 : Fin 3) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hx1 : 67108864 ≤ bounds "input1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "input1" := boundedIO.2.1 (1 : Fin 3) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hx2 : 32768 ≤ bounds "input2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "input2" := boundedIO.2.1 (2 : Fin 3) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 67108864 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h0 : 16777216 ≤ bounds "vto_copy" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [16777216] (i,PUnit.unit) < bounds "vto_copy" := boundedIO.2.2.2 (0 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h1 : 67108864 ≤ bounds "vto_copy_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "vto_copy_1" := boundedIO.2.2.2 (1 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h2 : 67108864 ≤ bounds "vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "vmul" := boundedIO.2.2.2 (2 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h3 : 67108864 ≤ bounds "vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "vadd" := boundedIO.2.2.2 (3 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h4 : 67108864 ≤ bounds "vto_copy_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "vto_copy_2" := boundedIO.2.2.2 (4 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h5 : 16777216 ≤ bounds "candidate_vto_copy" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [16777216] (i,PUnit.unit) < bounds "candidate_vto_copy" := boundedIO.2.2.2 (5 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h6 : 67108864 ≤ bounds "candidate_vto_copy_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "candidate_vto_copy_1" := boundedIO.2.2.2 (6 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h7 : 67108864 ≤ bounds "candidate_vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "candidate_vmul" := boundedIO.2.2.2 (7 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h8 : 67108864 ≤ bounds "candidate_vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "candidate_vadd" := boundedIO.2.2.2 (8 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h9 : 67108864 ≤ bounds "candidate_vto_copy_2" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [67108864] (i,PUnit.unit) < bounds "candidate_vto_copy_2" := boundedIO.2.2.2 (9 : Fin 10) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := source Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (Trace M Bool.false seed) := ⟨trace M Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty (Trace M Bool.true seed) := ⟨trace M Bool.true seed⟩
  refine ⟨?_, ?_, left.s5, right.s5, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M Bool.false bounds hx0 hx1 hx2 h0 h1 h2 h3 h4 hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M Bool.true bounds hx0 hx1 hx2 h5 h6 h7 h8 h9 hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s5.mem "out" (TileShape.linearIndex [67108864] j)) =
      mapCell id (right.s5.mem "out" (TileShape.linearIndex [67108864] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (trace_same_output M seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 67108864) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := 16777216) q "vto_copy" offset fun i => by
      have h : q ≠ "vto_copy" ∨ offset ≠ TileShape.linearIndex [16777216] (i,PUnit.unit) := outside.2 (0 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := 67108864) q "vto_copy_1" offset fun i => by
      have h : q ≠ "vto_copy_1" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (1 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := 67108864) q "vmul" offset fun i => by
      have h : q ≠ "vmul" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (2 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := 67108864) q "vadd" offset fun i => by
      have h : q ≠ "vadd" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (3 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o4 := outside_of_lanes (n := 67108864) q "vto_copy_2" offset fun i => by
      have h : q ≠ "vto_copy_2" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (4 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M Bool.false seed left q offset o0 o1 o2 o3 o4 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 67108864) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o5 := outside_of_lanes (n := 16777216) q "candidate_vto_copy" offset fun i => by
      have h : q ≠ "candidate_vto_copy" ∨ offset ≠ TileShape.linearIndex [16777216] (i,PUnit.unit) := outside.2 (5 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o6 := outside_of_lanes (n := 67108864) q "candidate_vto_copy_1" offset fun i => by
      have h : q ≠ "candidate_vto_copy_1" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (6 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o7 := outside_of_lanes (n := 67108864) q "candidate_vmul" offset fun i => by
      have h : q ≠ "candidate_vmul" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (7 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o8 := outside_of_lanes (n := 67108864) q "candidate_vadd" offset fun i => by
      have h : q ≠ "candidate_vadd" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (8 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o9 := outside_of_lanes (n := 67108864) q "candidate_vto_copy_2" offset fun i => by
      have h : q ≠ "candidate_vto_copy_2" ∨ offset ≠ TileShape.linearIndex [67108864] (i,PUnit.unit) := outside.2 (9 : Fin 10) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M Bool.true seed right q offset o5 o6 o7 o8 o9 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.HCPostForward
