import bench.support.FP.PointwiseScratch
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

/-! Complete execution equivalence of the unchanged pointwise memory graph.
Each source stage is copied verbatim. The source decomposition, every read
address, complete output and finite exterior frame are proved in Lean. -/
namespace VeriTile.Triton.FP.ScoreForAuxLoss
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vsum_1_ptr : RegionName := if candidate then "candidate_vsum_1" else "vsum_1"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  let vdiv_ptr : RegionName := if candidate then "candidate_vdiv" else "vdiv"
  triton {
    r0_z = tl.arange($(32768))
    r0_value = tl.sigmoid(tl.load($(input0_ptr) + ((((r0_z / $(128)) % $(256)) * $(128)) + (r0_z % $(128))), dtype=tl.float32))
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(32768)])
    tl.store($(vsigmoid_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(256))
    r1_lane = tl.arange($(128))
    r1_value = tl.sum(tl.load($(vsigmoid_ptr) + ((r1_z[:, None] * $(128)) + r1_lane[None, :]), dtype=tl.float32), axis=1)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(256)])
    tl.store($(vsum_1_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(256))
    r2_value = (tl.load($(vsum_1_ptr) + r2_z, dtype=tl.float32) + 0.00000000000000000001)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(256)])
    tl.store($(vadd_ptr) + r2_z, r2_value)
    r3_z = tl.arange($(32768))
    r3_value = (tl.load($(vsigmoid_ptr) + ((((r3_z / $(128)) % $(256)) * $(128)) + (r3_z % $(128))), dtype=tl.float32) / tl.load($(vadd_ptr) + ((r3_z / $(128)) % $(256)), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(32768)])
    tl.store($(vdiv_ptr) + r3_z, r3_value)
    z = tl.arange($(32768))
    value = tl.load($(vdiv_ptr) + ((((z / $(128)) % $(256)) * $(128)) + (z % $(128))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(32768)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.sigmoid(tl.load($(input0_ptr) + ((((r0_z / $(128)) % $(256)) * $(128)) + (r0_z % $(128))), dtype=tl.float32))
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vsigmoid_ptr) + r0_z, r0_value)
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
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vsum_1_ptr : RegionName := if candidate then "candidate_vsum_1" else "vsum_1"
  triton {
    r1_z = tl.arange($(n))
    r1_lane = tl.arange($(128))
    r1_value = tl.sum(tl.load($(vsigmoid_ptr) + ((r1_z[:, None] * $(128)) + r1_lane[None, :]), dtype=tl.float32), axis=1)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vsum_1_ptr) + r1_z, r1_value)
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

def stage2 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vsum_1_ptr : RegionName := if candidate then "candidate_vsum_1" else "vsum_1"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  triton {
    r2_z = tl.arange($(n))
    r2_value = (tl.load($(vsum_1_ptr) + r2_z, dtype=tl.float32) + 0.00000000000000000001)
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vadd_ptr) + r2_z, r2_value)
  }

def stage2Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage2 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage2, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage3 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vsigmoid_ptr : RegionName := if candidate then "candidate_vsigmoid" else "vsigmoid"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  let vdiv_ptr : RegionName := if candidate then "candidate_vdiv" else "vdiv"
  triton {
    r3_z = tl.arange($(n))
    r3_value = (tl.load($(vsigmoid_ptr) + ((((r3_z / $(128)) % $(256)) * $(128)) + (r3_z % $(128))), dtype=tl.float32) / tl.load($(vadd_ptr) + ((r3_z / $(128)) % $(256)), dtype=tl.float32))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vdiv_ptr) + r3_z, r3_value)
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

def stage4 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vdiv_ptr : RegionName := if candidate then "candidate_vdiv" else "vdiv"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vdiv_ptr) + ((((z / $(128)) % $(256)) * $(128)) + (z % $(128))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def stage4Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage4 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage4, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

/-- Every complete source statement occurs in the decomposition. -/
theorem source_stages (candidate : Bool) :
    (source candidate).surfaceBody =
      (stage0 candidate 32768).surfaceBody ++ ((stage1 candidate 256).surfaceBody ++ ((stage2 candidate 256).surfaceBody ++ ((stage3 candidate 32768).surfaceBody ++ ((stage4 candidate 32768).surfaceBody)))) := by rfl

alias read_bound_lt_32768 := VeriTile.Bench.Lemmas.IndexBounds.router_score

theorem read_bound_1_0 (n : Nat) (bounded : n ≤ 256) (i : TileIndex [n,128]) : ((i.1.val * 128) + i.2.1.val) < 32768 := by
  have hi := i.1.isLt
  have hj := i.2.1.isLt
  omega

theorem read_bound_2_0 (n : Nat) (bounded : n ≤ 256) (i : Fin n) : i.val < 256 := by
  have hi := i.isLt
  omega

theorem read_bound_3_1 (n : Nat) (bounded : n ≤ 32768) (i : Fin n) : ((i.val / 128) % 256) < 256 := by
  have hi := i.isLt
  omega

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ n ≤ offset) :
    (stage0Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsum_1" else "vsum_1") ∨ n ≤ offset) :
    (stage1Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage2_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ n ≤ offset) :
    (stage2Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage3_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ n ≤ offset) :
    (stage3Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage4_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage4Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 32768)
    (left right : State α)
    (h0 : ∀ i : Fin 32768, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin n) :
    (stage0Execution M Bool.false n left).val.mem "vsigmoid" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vsigmoid" i.val := by
  have r0 : left.mem "input0" (((((i.val / 128) % 256) * 128) + (i.val % 128))) = right.mem "input0" (((((i.val / 128) % 256) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_32768 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsigmoid" _ _ i.val i.isLt, dense_at n "candidate_vsigmoid" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 256)
    (left right : State α)
    (h0 : ∀ i : Fin 32768, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin n) :
    (stage1Execution M Bool.false n left).val.mem "vsum_1" i.val =
      (stage1Execution M Bool.true n right).val.mem "candidate_vsum_1" i.val := by
  have r0 (a : TileIndex [n,128]) : left.mem "vsigmoid" (((a.1.val * 128) + a.2.1.val)) = right.mem "candidate_vsigmoid" (((a.1.val * 128) + a.2.1.val)) := h0 ⟨_, read_bound_1_0 n bounded a⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsum_1" _ _ i.val i.isLt, dense_at n "candidate_vsum_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage2_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 256)
    (left right : State α)
    (h0 : ∀ i : Fin 256, left.mem "vsum_1" i.val = right.mem "candidate_vsum_1" i.val) (i : Fin n) :
    (stage2Execution M Bool.false n left).val.mem "vadd" i.val =
      (stage2Execution M Bool.true n right).val.mem "candidate_vadd" i.val := by
  have r0 : left.mem "vsum_1" (i.val) = right.mem "candidate_vsum_1" (i.val) := h0 ⟨_, read_bound_2_0 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vadd" _ _ i.val i.isLt, dense_at n "candidate_vadd" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage3_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 32768)
    (left right : State α)
    (h0 : ∀ i : Fin 32768, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val)
    (h1 : ∀ i : Fin 256, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin n) :
    (stage3Execution M Bool.false n left).val.mem "vdiv" i.val =
      (stage3Execution M Bool.true n right).val.mem "candidate_vdiv" i.val := by
  have r0 : left.mem "vsigmoid" (((((i.val / 128) % 256) * 128) + (i.val % 128))) = right.mem "candidate_vsigmoid" (((((i.val / 128) % 256) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_32768 n bounded i⟩
  have r1 : left.mem "vadd" (((i.val / 128) % 256)) = right.mem "candidate_vadd" (((i.val / 128) % 256)) := h1 ⟨_, read_bound_3_1 n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vdiv" _ _ i.val i.isLt, dense_at n "candidate_vdiv" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage4_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 32768)
    (left right : State α)
    (h0 : ∀ i : Fin 32768, left.mem "vdiv" i.val = right.mem "candidate_vdiv" i.val) (i : Fin n) :
    (stage4Execution M Bool.false n left).val.mem "out" i.val =
      (stage4Execution M Bool.true n right).val.mem "out" i.val := by
  have r0 : left.mem "vdiv" (((((i.val / 128) % 256) * 128) + (i.val % 128))) = right.mem "candidate_vdiv" (((((i.val / 128) % 256) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_32768 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  s3 : State α
  s4 : State α
  h0 : run M (stage0 candidate 32768).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 256).surfaceBody s0 = some s1
  h2 : run M (stage2 candidate 256).surfaceBody s1 = some s2
  h3 : run M (stage3 candidate 32768).surfaceBody s2 = some s3
  h4 : run M (stage4 candidate 32768).surfaceBody s3 = some s4

def trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) : Trace M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 32768 initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 256 s0
  obtain ⟨s2,h2⟩ := stage2Execution M candidate 256 s1
  obtain ⟨s3,h3⟩ := stage3Execution M candidate 32768 s2
  obtain ⟨s4,h4⟩ := stage4Execution M candidate 32768 s3
  exact ⟨s0,s1,s2,s3,s4,h0,h1,h2,h3,h4⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) :
    run M (source candidate).surfaceBody initial = some t.s4 := by
  rw [source_stages]
  rw [run_append, t.h0]
  simp only [Option.bind_some]
  rw [run_append, t.h1]
  simp only [Option.bind_some]
  rw [run_append, t.h2]
  simp only [Option.bind_some]
  rw [run_append, t.h3]
  simp only [Option.bind_some]
  exact t.h4

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage0 candidate 32768).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ 32768 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage0Execution M candidate 32768 s).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate 32768 s).property)
  rw [eq]
  exact stage0_frame M candidate 32768 s q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false 32768).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true 32768).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 32768, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin 32768) :
    lout.mem "vsigmoid" i.val = rout.mem "candidate_vsigmoid" i.val := by
  have el : lout = (stage0Execution M Bool.false 32768 left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false 32768 left).property)
  have er : rout = (stage0Execution M Bool.true 32768 right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true 32768 right).property)
  rw [el,er]
  exact stage0_same M 32768 (by decide) left right h0 i

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage1 candidate 256).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsum_1" else "vsum_1") ∨ 256 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage1Execution M candidate 256 s).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate 256 s).property)
  rw [eq]
  exact stage1_frame M candidate 256 s q offset outside

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false 256).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true 256).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 32768, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val) (i : Fin 256) :
    lout.mem "vsum_1" i.val = rout.mem "candidate_vsum_1" i.val := by
  have el : lout = (stage1Execution M Bool.false 256 left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false 256 left).property)
  have er : rout = (stage1Execution M Bool.true 256 right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true 256 right).property)
  rw [el,er]
  exact stage1_same M 256 (by decide) left right h0 i

theorem stage2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage2 candidate 256).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 256 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage2Execution M candidate 256 s).val :=
    Option.some.inj (executed.symm.trans (stage2Execution M candidate 256 s).property)
  rw [eq]
  exact stage2_frame M candidate 256 s q offset outside

theorem stage2_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage2 Bool.false 256).surfaceBody left = some lout)
    (re : run M (stage2 Bool.true 256).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 256, left.mem "vsum_1" i.val = right.mem "candidate_vsum_1" i.val) (i : Fin 256) :
    lout.mem "vadd" i.val = rout.mem "candidate_vadd" i.val := by
  have el : lout = (stage2Execution M Bool.false 256 left).val :=
    Option.some.inj (le.symm.trans (stage2Execution M Bool.false 256 left).property)
  have er : rout = (stage2Execution M Bool.true 256 right).val :=
    Option.some.inj (re.symm.trans (stage2Execution M Bool.true 256 right).property)
  rw [el,er]
  exact stage2_same M 256 (by decide) left right h0 i

theorem stage3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage3 candidate 32768).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ 32768 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage3Execution M candidate 32768 s).val :=
    Option.some.inj (executed.symm.trans (stage3Execution M candidate 32768 s).property)
  rw [eq]
  exact stage3_frame M candidate 32768 s q offset outside

theorem stage3_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage3 Bool.false 32768).surfaceBody left = some lout)
    (re : run M (stage3 Bool.true 32768).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 32768, left.mem "vsigmoid" i.val = right.mem "candidate_vsigmoid" i.val)
    (h1 : ∀ i : Fin 256, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin 32768) :
    lout.mem "vdiv" i.val = rout.mem "candidate_vdiv" i.val := by
  have el : lout = (stage3Execution M Bool.false 32768 left).val :=
    Option.some.inj (le.symm.trans (stage3Execution M Bool.false 32768 left).property)
  have er : rout = (stage3Execution M Bool.true 32768 right).val :=
    Option.some.inj (re.symm.trans (stage3Execution M Bool.true 32768 right).property)
  rw [el,er]
  exact stage3_same M 32768 (by decide) left right h0 h1 i

theorem stage4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage4 candidate 32768).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ 32768 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage4Execution M candidate 32768 s).val :=
    Option.some.inj (executed.symm.trans (stage4Execution M candidate 32768 s).property)
  rw [eq]
  exact stage4_frame M candidate 32768 s q offset outside

theorem stage4_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage4 Bool.false 32768).surfaceBody left = some lout)
    (re : run M (stage4 Bool.true 32768).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 32768, left.mem "vdiv" i.val = right.mem "candidate_vdiv" i.val) (i : Fin 32768) :
    lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage4Execution M Bool.false 32768 left).val :=
    Option.some.inj (le.symm.trans (stage4Execution M Bool.false 32768 left).property)
  have er : rout = (stage4Execution M Bool.true 32768 right).val :=
    Option.some.inj (re.symm.trans (stage4Execution M Bool.true 32768 right).property)
  rw [el,er]
  exact stage4_same M 32768 (by decide) left right h0 i

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α)
    (initial : State α) (left : Trace M Bool.false initial) (right : Trace M Bool.true initial) (i : Fin 32768) :
    left.s4.mem "out" i.val = right.s4.mem "out" i.val := by
  have d0_0 : ∀ k : Fin 32768, initial.mem "input0" k.val = initial.mem "input0" k.val := by
    intro k
    try rfl
  have v0 : ∀ k : Fin 32768, left.s0.mem "vsigmoid" k.val = right.s0.mem "candidate_vsigmoid" k.val := by
    intro k
    exact stage0_same_run M initial initial left.s0 right.s0 left.h0 right.h0 d0_0 k
  have d1_0 : ∀ k : Fin 32768, left.s0.mem "vsigmoid" k.val = right.s0.mem "candidate_vsigmoid" k.val := by
    intro k
    exact v0 k
  have v1 : ∀ k : Fin 256, left.s1.mem "vsum_1" k.val = right.s1.mem "candidate_vsum_1" k.val := by
    intro k
    exact stage1_same_run M left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 d1_0 k
  have d2_0 : ∀ k : Fin 256, left.s1.mem "vsum_1" k.val = right.s1.mem "candidate_vsum_1" k.val := by
    intro k
    exact v1 k
  have v2 : ∀ k : Fin 256, left.s2.mem "vadd" k.val = right.s2.mem "candidate_vadd" k.val := by
    intro k
    exact stage2_same_run M left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 d2_0 k
  have d3_0 : ∀ k : Fin 32768, left.s2.mem "vsigmoid" k.val = right.s2.mem "candidate_vsigmoid" k.val := by
    intro k
    rw [stage2_frame_run M Bool.false left.s1 left.s2 left.h2 "vsigmoid" k.val (Or.inl (by decide)),
      stage2_frame_run M Bool.true right.s1 right.s2 right.h2 "candidate_vsigmoid" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "vsigmoid" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "candidate_vsigmoid" k.val (Or.inl (by decide))]
    exact v0 k
  have d3_1 : ∀ k : Fin 256, left.s2.mem "vadd" k.val = right.s2.mem "candidate_vadd" k.val := by
    intro k
    exact v2 k
  have v3 : ∀ k : Fin 32768, left.s3.mem "vdiv" k.val = right.s3.mem "candidate_vdiv" k.val := by
    intro k
    exact stage3_same_run M left.s2 right.s2 left.s3 right.s3 left.h3 right.h3 d3_0 d3_1 k
  have d4_0 : ∀ k : Fin 32768, left.s3.mem "vdiv" k.val = right.s3.mem "candidate_vdiv" k.val := by
    intro k
    exact v3 k
  have v4 : ∀ k : Fin 32768, left.s4.mem "out" k.val = right.s4.mem "out" k.val := by
    intro k
    exact stage4_same_run M left.s3 right.s3 left.s4 right.s4 left.h4 right.h4 d4_0 k
  exact v4 i

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vsigmoid" else "vsigmoid") ∨ 32768 ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vsum_1" else "vsum_1") ∨ 256 ≤ offset)
    (h2 : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 256 ≤ offset)
    (h3 : q ≠ (if candidate then "candidate_vdiv" else "vdiv") ∨ 32768 ≤ offset)
    (h4 : q ≠ "out" ∨ 32768 ≤ offset)
    : t.s4.mem q offset = initial.mem q offset := by
  rw [stage4_frame_run M candidate t.s3 t.s4 t.h4 q offset h4,
    stage3_frame_run M candidate t.s2 t.s3 t.h3 q offset h3,
    stage2_frame_run M candidate t.s1 t.s2 t.h2 q offset h2,
    stage1_frame_run M candidate t.s0 t.s1 t.h1 q offset h1,
    stage0_frame_run M candidate initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 32768)
    (bounds : RegionName → Nat)
    (hr0 : 32768 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid")) (s : State α) :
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 256)
    (bounds : RegionName → Nat)
    (hr0 : 32768 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (hw : n ≤ bounds (if candidate then "candidate_vsum_1" else "vsum_1")) (s : State α) :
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
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | (intro i j
         refine Nat.lt_of_lt_of_le ?_ hr0
         have hi := i.isLt
         have hj := j.isLt
         omega)
      | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage2_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 256)
    (bounds : RegionName → Nat)
    (hr0 : 256 ≤ bounds (if candidate then "candidate_vsum_1" else "vsum_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vadd" else "vadd")) (s : State α) :
    Safety.traceSafeList M bounds (stage2 candidate n).surfaceBody s := by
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage3_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 32768)
    (bounds : RegionName → Nat)
    (hr0 : 32768 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (hr1 : 256 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (hw : n ≤ bounds (if candidate then "candidate_vdiv" else "vdiv")) (s : State α) :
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | (refine Nat.lt_of_lt_of_le ?_ hr1; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage4_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 32768)
    (bounds : RegionName → Nat)
    (hr0 : 32768 ≤ bounds (if candidate then "candidate_vdiv" else "vdiv"))
    (hw : n ≤ bounds "out") (s : State α) :
    Safety.traceSafeList M bounds (stage4 candidate n).surfaceBody s := by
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (bounds : RegionName → Nat)
    (hx0 : 32768 ≤ bounds "input0")
    (h0 : 32768 ≤ bounds (if candidate then "candidate_vsigmoid" else "vsigmoid"))
    (h1 : 256 ≤ bounds (if candidate then "candidate_vsum_1" else "vsum_1"))
    (h2 : 256 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (h3 : 32768 ≤ bounds (if candidate then "candidate_vdiv" else "vdiv"))
    (h4 : 32768 ≤ bounds "out")
    (initial : State α) (chain : Trace M candidate initial) :
    Safety.traceSafeList M bounds (source candidate).surfaceBody initial := by
  rw [source_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 32768 (by decide) bounds hx0 h0 initial, ?_⟩
  intro t0 hrun0
  have e0 : t0 = chain.s0 := Option.some.inj (hrun0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate 256 (by decide) bounds h0 h1 chain.s0, ?_⟩
  intro t1 hrun1
  have e1 : t1 = chain.s1 := Option.some.inj (hrun1.symm.trans chain.h1)
  subst t1
  rw [Safety.traceSafeList_append]
  refine ⟨stage2_safe M candidate 256 (by decide) bounds h1 h2 chain.s1, ?_⟩
  intro t2 hrun2
  have e2 : t2 = chain.s2 := Option.some.inj (hrun2.symm.trans chain.h2)
  subst t2
  rw [Safety.traceSafeList_append]
  refine ⟨stage3_safe M candidate 32768 (by decide) bounds h0 h2 h3 chain.s2, ?_⟩
  intro t3 hrun3
  have e3 : t3 = chain.s3 := Option.some.inj (hrun3.symm.trans chain.h3)
  subst t3
  exact stage4_safe M candidate 32768 (by decide) bounds h3 h4 chain.s3

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.real,[32768],"input0"⟩]
  outputs := [⟨.real,[32768],"out"⟩]
  scratch := [⟨.real,[32768],"vsigmoid"⟩,
    ⟨.real,[256],"vsum_1"⟩,
    ⟨.real,[256],"vadd"⟩,
    ⟨.real,[32768],"vdiv"⟩,
    ⟨.real,[32768],"candidate_vsigmoid"⟩,
    ⟨.real,[256],"candidate_vsum_1"⟩,
    ⟨.real,[256],"candidate_vadd"⟩,
    ⟨.real,[32768],"candidate_vdiv"⟩]
  buffers := ["input0", "out", "vsigmoid", "vsum_1", "vadd", "vdiv", "candidate_vsigmoid", "candidate_vsum_1", "candidate_vadd", "candidate_vdiv"]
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
  have hx0 : 32768 ≤ bounds "input0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "input0" := boundedIO.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 32768 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h0 : 32768 ≤ bounds "vsigmoid" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "vsigmoid" := boundedIO.2.2.2 (0 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h1 : 256 ≤ bounds "vsum_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "vsum_1" := boundedIO.2.2.2 (1 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h2 : 256 ≤ bounds "vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "vadd" := boundedIO.2.2.2 (2 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h3 : 32768 ≤ bounds "vdiv" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "vdiv" := boundedIO.2.2.2 (3 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h4 : 32768 ≤ bounds "candidate_vsigmoid" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "candidate_vsigmoid" := boundedIO.2.2.2 (4 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h5 : 256 ≤ bounds "candidate_vsum_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "candidate_vsum_1" := boundedIO.2.2.2 (5 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h6 : 256 ≤ bounds "candidate_vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "candidate_vadd" := boundedIO.2.2.2 (6 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h7 : 32768 ≤ bounds "candidate_vdiv" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "candidate_vdiv" := boundedIO.2.2.2 (7 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := source Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (Trace M Bool.false seed) := ⟨trace M Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty (Trace M Bool.true seed) := ⟨trace M Bool.true seed⟩
  refine ⟨?_, ?_, left.s4, right.s4, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M Bool.false bounds hx0 h0 h1 h2 h3 hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M Bool.true bounds hx0 h4 h5 h6 h7 hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s4.mem "out" (TileShape.linearIndex [32768] j)) =
      mapCell id (right.s4.mem "out" (TileShape.linearIndex [32768] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (trace_same_output M seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 32768) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [32768] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := 32768) q "vsigmoid" offset fun i => by
      have h : q ≠ "vsigmoid" ∨ offset ≠ TileShape.linearIndex [32768] (i,PUnit.unit) := outside.2 (0 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := 256) q "vsum_1" offset fun i => by
      have h : q ≠ "vsum_1" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (1 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := 256) q "vadd" offset fun i => by
      have h : q ≠ "vadd" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (2 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := 32768) q "vdiv" offset fun i => by
      have h : q ≠ "vdiv" ∨ offset ≠ TileShape.linearIndex [32768] (i,PUnit.unit) := outside.2 (3 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M Bool.false seed left q offset o0 o1 o2 o3 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 32768) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [32768] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o4 := outside_of_lanes (n := 32768) q "candidate_vsigmoid" offset fun i => by
      have h : q ≠ "candidate_vsigmoid" ∨ offset ≠ TileShape.linearIndex [32768] (i,PUnit.unit) := outside.2 (4 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o5 := outside_of_lanes (n := 256) q "candidate_vsum_1" offset fun i => by
      have h : q ≠ "candidate_vsum_1" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (5 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o6 := outside_of_lanes (n := 256) q "candidate_vadd" offset fun i => by
      have h : q ≠ "candidate_vadd" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (6 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o7 := outside_of_lanes (n := 32768) q "candidate_vdiv" offset fun i => by
      have h : q ≠ "candidate_vdiv" ∨ offset ≠ TileShape.linearIndex [32768] (i,PUnit.unit) := outside.2 (7 : Fin 8) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M Bool.true seed right q offset o4 o5 o6 o7 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.ScoreForAuxLoss
