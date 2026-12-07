import bench.support.FP.PointwiseScratch
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

/-! Complete execution equivalence of the unchanged pointwise memory graph.
Each source stage is copied verbatim. The source decomposition, every read
address, complete output and finite exterior frame are proved in Lean. -/
namespace VeriTile.Triton.FP.ExpertBiasUpdate
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vsum_1_ptr : RegionName := if candidate then "candidate_vsum_1" else "vsum_1"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vsub_ptr : RegionName := if candidate then "candidate_vsub" else "vsub"
  let vsign_ptr : RegionName := if candidate then "candidate_vsign" else "vsign"
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  triton {
    r0_z = tl.arange($(4))
    r0_lane = tl.arange($(128))
    r0_value = tl.sum(tl.load($(input0_ptr) + ((r0_z[:, None] * $(128)) + r0_lane[None, :]), dtype=tl.float32), axis=1)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(4)])
    tl.store($(vsum_1_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(512))
    r1_value = (tl.load($(input0_ptr) + ((((r1_z / $(128)) % $(4)) * $(128)) + (r1_z % $(128))), dtype=tl.float32) * 128.0)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(512)])
    tl.store($(vmul_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(512))
    r2_value = (tl.load($(vsum_1_ptr) + ((r2_z / $(128)) % $(4)), dtype=tl.float32) - tl.load($(vmul_ptr) + ((((r2_z / $(128)) % $(4)) * $(128)) + (r2_z % $(128))), dtype=tl.float32))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(512)])
    tl.store($(vsub_ptr) + r2_z, r2_value)
    r3_z = tl.arange($(512))
    r3_value = tl.where(tl.load($(vsub_ptr) + ((((r3_z / $(128)) % $(4)) * $(128)) + (r3_z % $(128))), dtype=tl.float32) > 0.0, 1.0, tl.where(tl.load($(vsub_ptr) + ((((r3_z / $(128)) % $(4)) * $(128)) + (r3_z % $(128))), dtype=tl.float32) < 0.0, -1.0, 0.0))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(512)])
    tl.store($(vsign_ptr) + r3_z, r3_value)
    r4_z = tl.arange($(512))
    r4_value = (tl.load($(vsign_ptr) + ((((r4_z / $(128)) % $(4)) * $(128)) + (r4_z % $(128))), dtype=tl.float32) * 0.001)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(512)])
    tl.store($(vmul_1_ptr) + r4_z, r4_value)
    r5_z = tl.arange($(512))
    r5_value = ((-0.05 + ((((r5_z / $(128)) % $(4)) * $(128)) + (r5_z % $(128))) * 0.00019569471624266145) + tl.load($(vmul_1_ptr) + ((((r5_z / $(128)) % $(4)) * $(128)) + (r5_z % $(128))), dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(512)])
    tl.store($(vadd_ptr) + r5_z, r5_value)
    z = tl.arange($(512))
    value = tl.load($(vadd_ptr) + ((((z / $(128)) % $(4)) * $(128)) + (z % $(128))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(512)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vsum_1_ptr : RegionName := if candidate then "candidate_vsum_1" else "vsum_1"
  triton {
    r0_z = tl.arange($(n))
    r0_lane = tl.arange($(128))
    r0_value = tl.sum(tl.load($(input0_ptr) + ((r0_z[:, None] * $(128)) + r0_lane[None, :]), dtype=tl.float32), axis=1)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vsum_1_ptr) + r0_z, r0_value)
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
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  triton {
    r1_z = tl.arange($(n))
    r1_value = (tl.load($(input0_ptr) + ((((r1_z / $(128)) % $(4)) * $(128)) + (r1_z % $(128))), dtype=tl.float32) * 128.0)
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vmul_ptr) + r1_z, r1_value)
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
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vsub_ptr : RegionName := if candidate then "candidate_vsub" else "vsub"
  triton {
    r2_z = tl.arange($(n))
    r2_value = (tl.load($(vsum_1_ptr) + ((r2_z / $(128)) % $(4)), dtype=tl.float32) - tl.load($(vmul_ptr) + ((((r2_z / $(128)) % $(4)) * $(128)) + (r2_z % $(128))), dtype=tl.float32))
    r2_value = r2_value.to(tl.float32)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vsub_ptr) + r2_z, r2_value)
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
  let vsub_ptr : RegionName := if candidate then "candidate_vsub" else "vsub"
  let vsign_ptr : RegionName := if candidate then "candidate_vsign" else "vsign"
  triton {
    r3_z = tl.arange($(n))
    r3_value = tl.where(tl.load($(vsub_ptr) + ((((r3_z / $(128)) % $(4)) * $(128)) + (r3_z % $(128))), dtype=tl.float32) > 0.0, 1.0, tl.where(tl.load($(vsub_ptr) + ((((r3_z / $(128)) % $(4)) * $(128)) + (r3_z % $(128))), dtype=tl.float32) < 0.0, -1.0, 0.0))
    r3_value = r3_value.to(tl.float32)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vsign_ptr) + r3_z, r3_value)
  }

def stage3Execution {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool) (n : Nat) (s : State α) :
    {t : State α // run M (stage3 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage3, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, numericLt, hlt, natLt, natLe, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage4 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vsign_ptr : RegionName := if candidate then "candidate_vsign" else "vsign"
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  triton {
    r4_z = tl.arange($(n))
    r4_value = (tl.load($(vsign_ptr) + ((((r4_z / $(128)) % $(4)) * $(128)) + (r4_z % $(128))), dtype=tl.float32) * 0.001)
    r4_value = r4_value.to(tl.float32)
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(vmul_1_ptr) + r4_z, r4_value)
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

def stage5 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmul_1_ptr : RegionName := if candidate then "candidate_vmul_1" else "vmul_1"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  triton {
    r5_z = tl.arange($(n))
    r5_value = ((-0.05 + ((((r5_z / $(128)) % $(4)) * $(128)) + (r5_z % $(128))) * 0.00019569471624266145) + tl.load($(vmul_1_ptr) + ((((r5_z / $(128)) % $(4)) * $(128)) + (r5_z % $(128))), dtype=tl.float32))
    r5_value = r5_value.to(tl.float32)
    r5_value = tl.broadcast_to(r5_value, [$(n)])
    tl.store($(vadd_ptr) + r5_z, r5_value)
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
  let out_ptr : RegionName := "out"
  let vadd_ptr : RegionName := if candidate then "candidate_vadd" else "vadd"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vadd_ptr) + ((((z / $(128)) % $(4)) * $(128)) + (z % $(128))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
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

/-- Every complete source statement occurs in the decomposition. -/
theorem source_stages (candidate : Bool) :
    (source candidate).surfaceBody =
      (stage0 candidate 4).surfaceBody ++ ((stage1 candidate 512).surfaceBody ++ ((stage2 candidate 512).surfaceBody ++ ((stage3 candidate 512).surfaceBody ++ ((stage4 candidate 512).surfaceBody ++ ((stage5 candidate 512).surfaceBody ++ ((stage6 candidate 512).surfaceBody)))))) := by rfl

alias read_bound_0_0 := VeriTile.Bench.Lemmas.IndexBounds.expert_bias_tile

alias read_bound_lt_512 := VeriTile.Bench.Lemmas.IndexBounds.expert_bias_flat

alias read_bound_2_0 := VeriTile.Bench.Lemmas.IndexBounds.expert_bias_row

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsum_1" else "vsum_1") ∨ n ≤ offset) :
    (stage0Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    (stage1Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage2_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsub" else "vsub") ∨ n ≤ offset) :
    (stage2Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage3_frame {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vsign" else "vsign") ∨ n ≤ offset) :
    (stage3Execution M lt hlt candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage4_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ n ≤ offset) :
    (stage4Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage5_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ n ≤ offset) :
    (stage5Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage6_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage6Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage6Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 4)
    (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin n) :
    (stage0Execution M Bool.false n left).val.mem "vsum_1" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vsum_1" i.val := by
  have r0 (a : TileIndex [n,128]) : left.mem "input0" (((a.1.val * 128) + a.2.1.val)) = right.mem "input0" (((a.1.val * 128) + a.2.1.val)) := h0 ⟨_, read_bound_0_0 n bounded a⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsum_1" _ _ i.val i.isLt, dense_at n "candidate_vsum_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 512)
    (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin n) :
    (stage1Execution M Bool.false n left).val.mem "vmul" i.val =
      (stage1Execution M Bool.true n right).val.mem "candidate_vmul" i.val := by
  have r0 : left.mem "input0" (((((i.val / 128) % 4) * 128) + (i.val % 128))) = right.mem "input0" (((((i.val / 128) % 4) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_512 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul" _ _ i.val i.isLt, dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage2_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 512)
    (left right : State α)
    (h0 : ∀ i : Fin 4, left.mem "vsum_1" i.val = right.mem "candidate_vsum_1" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin n) :
    (stage2Execution M Bool.false n left).val.mem "vsub" i.val =
      (stage2Execution M Bool.true n right).val.mem "candidate_vsub" i.val := by
  have r0 : left.mem "vsum_1" (((i.val / 128) % 4)) = right.mem "candidate_vsum_1" (((i.val / 128) % 4)) := h0 ⟨_, read_bound_2_0 n bounded i⟩
  have r1 : left.mem "vmul" (((((i.val / 128) % 4) * 128) + (i.val % 128))) = right.mem "candidate_vmul" (((((i.val / 128) % 4) * 128) + (i.val % 128))) := h1 ⟨_, read_bound_lt_512 n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsub" _ _ i.val i.isLt, dense_at n "candidate_vsub" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage3_same {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (n : Nat) (bounded : n ≤ 512)
    (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsub" i.val = right.mem "candidate_vsub" i.val) (i : Fin n) :
    (stage3Execution M lt hlt Bool.false n left).val.mem "vsign" i.val =
      (stage3Execution M lt hlt Bool.true n right).val.mem "candidate_vsign" i.val := by
  have r0 : left.mem "vsub" (((((i.val / 128) % 4) * 128) + (i.val % 128))) = right.mem "candidate_vsub" (((((i.val / 128) % 4) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_512 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vsign" _ _ i.val i.isLt, dense_at n "candidate_vsign" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, r0]
  rfl

theorem stage4_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 512)
    (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsign" i.val = right.mem "candidate_vsign" i.val) (i : Fin n) :
    (stage4Execution M Bool.false n left).val.mem "vmul_1" i.val =
      (stage4Execution M Bool.true n right).val.mem "candidate_vmul_1" i.val := by
  have r0 : left.mem "vsign" (((((i.val / 128) % 4) * 128) + (i.val % 128))) = right.mem "candidate_vsign" (((((i.val / 128) % 4) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_512 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul_1" _ _ i.val i.isLt, dense_at n "candidate_vmul_1" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage5_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 512)
    (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_1" i.val = right.mem "candidate_vmul_1" i.val) (i : Fin n) :
    (stage5Execution M Bool.false n left).val.mem "vadd" i.val =
      (stage5Execution M Bool.true n right).val.mem "candidate_vadd" i.val := by
  have r0 : left.mem "vmul_1" (((((i.val / 128) % 4) * 128) + (i.val % 128))) = right.mem "candidate_vmul_1" (((((i.val / 128) % 4) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_512 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage5Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vadd" _ _ i.val i.isLt, dense_at n "candidate_vadd" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

theorem stage6_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 512)
    (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin n) :
    (stage6Execution M Bool.false n left).val.mem "out" i.val =
      (stage6Execution M Bool.true n right).val.mem "out" i.val := by
  have r0 : left.mem "vadd" (((((i.val / 128) % 4) * 128) + (i.val % 128))) = right.mem "candidate_vadd" (((((i.val / 128) % 4) * 128) + (i.val % 128))) := h0 ⟨_, read_bound_lt_512 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage6Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, r0]

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  s3 : State α
  s4 : State α
  s5 : State α
  s6 : State α
  h0 : run M (stage0 candidate 4).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 512).surfaceBody s0 = some s1
  h2 : run M (stage2 candidate 512).surfaceBody s1 = some s2
  h3 : run M (stage3 candidate 512).surfaceBody s2 = some s3
  h4 : run M (stage4 candidate 512).surfaceBody s3 = some s4
  h5 : run M (stage5 candidate 512).surfaceBody s4 = some s5
  h6 : run M (stage6 candidate 512).surfaceBody s5 = some s6

def trace {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool) (initial : State α) : Trace M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 4 initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 512 s0
  obtain ⟨s2,h2⟩ := stage2Execution M candidate 512 s1
  obtain ⟨s3,h3⟩ := stage3Execution M lt hlt candidate 512 s2
  obtain ⟨s4,h4⟩ := stage4Execution M candidate 512 s3
  obtain ⟨s5,h5⟩ := stage5Execution M candidate 512 s4
  obtain ⟨s6,h6⟩ := stage6Execution M candidate 512 s5
  exact ⟨s0,s1,s2,s3,s4,s5,s6,h0,h1,h2,h3,h4,h5,h6⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) :
    run M (source candidate).surfaceBody initial = some t.s6 := by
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
  rw [run_append, t.h5]
  simp only [Option.bind_some]
  exact t.h6

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage0 candidate 4).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsum_1" else "vsum_1") ∨ 4 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage0Execution M candidate 4 s).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate 4 s).property)
  rw [eq]
  exact stage0_frame M candidate 4 s q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false 4).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true 4).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 512, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin 4) :
    lout.mem "vsum_1" i.val = rout.mem "candidate_vsum_1" i.val := by
  have el : lout = (stage0Execution M Bool.false 4 left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false 4 left).property)
  have er : rout = (stage0Execution M Bool.true 4 right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true 4 right).property)
  rw [el,er]
  exact stage0_same M 4 (by decide) left right h0 i

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage1 candidate 512).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 512 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage1Execution M candidate 512 s).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate 512 s).property)
  rw [eq]
  exact stage1_frame M candidate 512 s q offset outside

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false 512).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true 512).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 512, left.mem "input0" i.val = right.mem "input0" i.val) (i : Fin 512) :
    lout.mem "vmul" i.val = rout.mem "candidate_vmul" i.val := by
  have el : lout = (stage1Execution M Bool.false 512 left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false 512 left).property)
  have er : rout = (stage1Execution M Bool.true 512 right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true 512 right).property)
  rw [el,er]
  exact stage1_same M 512 (by decide) left right h0 i

theorem stage2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage2 candidate 512).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsub" else "vsub") ∨ 512 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage2Execution M candidate 512 s).val :=
    Option.some.inj (executed.symm.trans (stage2Execution M candidate 512 s).property)
  rw [eq]
  exact stage2_frame M candidate 512 s q offset outside

theorem stage2_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage2 Bool.false 512).surfaceBody left = some lout)
    (re : run M (stage2 Bool.true 512).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 4, left.mem "vsum_1" i.val = right.mem "candidate_vsum_1" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin 512) :
    lout.mem "vsub" i.val = rout.mem "candidate_vsub" i.val := by
  have el : lout = (stage2Execution M Bool.false 512 left).val :=
    Option.some.inj (le.symm.trans (stage2Execution M Bool.false 512 left).property)
  have er : rout = (stage2Execution M Bool.true 512 right).val :=
    Option.some.inj (re.symm.trans (stage2Execution M Bool.true 512 right).property)
  rw [el,er]
  exact stage2_same M 512 (by decide) left right h0 h1 i

theorem stage3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool)
    (s t : State α) (executed : run M (stage3 candidate 512).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vsign" else "vsign") ∨ 512 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage3Execution M lt hlt candidate 512 s).val :=
    Option.some.inj (executed.symm.trans (stage3Execution M lt hlt candidate 512 s).property)
  rw [eq]
  exact stage3_frame M lt hlt candidate 512 s q offset outside

theorem stage3_same_run {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt)
    (left right lout rout : State α)
    (le : run M (stage3 Bool.false 512).surfaceBody left = some lout)
    (re : run M (stage3 Bool.true 512).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsub" i.val = right.mem "candidate_vsub" i.val) (i : Fin 512) :
    lout.mem "vsign" i.val = rout.mem "candidate_vsign" i.val := by
  have el : lout = (stage3Execution M lt hlt Bool.false 512 left).val :=
    Option.some.inj (le.symm.trans (stage3Execution M lt hlt Bool.false 512 left).property)
  have er : rout = (stage3Execution M lt hlt Bool.true 512 right).val :=
    Option.some.inj (re.symm.trans (stage3Execution M lt hlt Bool.true 512 right).property)
  rw [el,er]
  exact stage3_same M lt hlt 512 (by decide) left right h0 i

theorem stage4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage4 candidate 512).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ 512 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage4Execution M candidate 512 s).val :=
    Option.some.inj (executed.symm.trans (stage4Execution M candidate 512 s).property)
  rw [eq]
  exact stage4_frame M candidate 512 s q offset outside

theorem stage4_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage4 Bool.false 512).surfaceBody left = some lout)
    (re : run M (stage4 Bool.true 512).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsign" i.val = right.mem "candidate_vsign" i.val) (i : Fin 512) :
    lout.mem "vmul_1" i.val = rout.mem "candidate_vmul_1" i.val := by
  have el : lout = (stage4Execution M Bool.false 512 left).val :=
    Option.some.inj (le.symm.trans (stage4Execution M Bool.false 512 left).property)
  have er : rout = (stage4Execution M Bool.true 512 right).val :=
    Option.some.inj (re.symm.trans (stage4Execution M Bool.true 512 right).property)
  rw [el,er]
  exact stage4_same M 512 (by decide) left right h0 i

theorem stage5_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage5 candidate 512).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 512 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage5Execution M candidate 512 s).val :=
    Option.some.inj (executed.symm.trans (stage5Execution M candidate 512 s).property)
  rw [eq]
  exact stage5_frame M candidate 512 s q offset outside

theorem stage5_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage5 Bool.false 512).surfaceBody left = some lout)
    (re : run M (stage5 Bool.true 512).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_1" i.val = right.mem "candidate_vmul_1" i.val) (i : Fin 512) :
    lout.mem "vadd" i.val = rout.mem "candidate_vadd" i.val := by
  have el : lout = (stage5Execution M Bool.false 512 left).val :=
    Option.some.inj (le.symm.trans (stage5Execution M Bool.false 512 left).property)
  have er : rout = (stage5Execution M Bool.true 512 right).val :=
    Option.some.inj (re.symm.trans (stage5Execution M Bool.true 512 right).property)
  rw [el,er]
  exact stage5_same M 512 (by decide) left right h0 i

theorem stage6_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (s t : State α) (executed : run M (stage6 candidate 512).surfaceBody s = some t)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ 512 ≤ offset) :
    t.mem q offset = s.mem q offset := by
  have eq : t = (stage6Execution M candidate 512 s).val :=
    Option.some.inj (executed.symm.trans (stage6Execution M candidate 512 s).property)
  rw [eq]
  exact stage6_frame M candidate 512 s q offset outside

theorem stage6_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run M (stage6 Bool.false 512).surfaceBody left = some lout)
    (re : run M (stage6 Bool.true 512).surfaceBody right = some rout)
    (h0 : ∀ i : Fin 512, left.mem "vadd" i.val = right.mem "candidate_vadd" i.val) (i : Fin 512) :
    lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage6Execution M Bool.false 512 left).val :=
    Option.some.inj (le.symm.trans (stage6Execution M Bool.false 512 left).property)
  have er : rout = (stage6Execution M Bool.true 512 right).val :=
    Option.some.inj (re.symm.trans (stage6Execution M Bool.true 512 right).property)
  rw [el,er]
  exact stage6_same M 512 (by decide) left right h0 i

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt)
    (initial : State α) (left : Trace M Bool.false initial) (right : Trace M Bool.true initial) (i : Fin 512) :
    left.s6.mem "out" i.val = right.s6.mem "out" i.val := by
  have d0_0 : ∀ k : Fin 512, initial.mem "input0" k.val = initial.mem "input0" k.val := by
    intro k
    try rfl
  have v0 : ∀ k : Fin 4, left.s0.mem "vsum_1" k.val = right.s0.mem "candidate_vsum_1" k.val := by
    intro k
    exact stage0_same_run M initial initial left.s0 right.s0 left.h0 right.h0 d0_0 k
  have d1_0 : ∀ k : Fin 512, left.s0.mem "input0" k.val = right.s0.mem "input0" k.val := by
    intro k
    rw [stage0_frame_run M Bool.false initial left.s0 left.h0 "input0" k.val (Or.inl (by decide)),
      stage0_frame_run M Bool.true initial right.s0 right.h0 "input0" k.val (Or.inl (by decide))]
    try rfl
  have v1 : ∀ k : Fin 512, left.s1.mem "vmul" k.val = right.s1.mem "candidate_vmul" k.val := by
    intro k
    exact stage1_same_run M left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 d1_0 k
  have d2_0 : ∀ k : Fin 4, left.s1.mem "vsum_1" k.val = right.s1.mem "candidate_vsum_1" k.val := by
    intro k
    rw [stage1_frame_run M Bool.false left.s0 left.s1 left.h1 "vsum_1" k.val (Or.inl (by decide)),
      stage1_frame_run M Bool.true right.s0 right.s1 right.h1 "candidate_vsum_1" k.val (Or.inl (by decide))]
    exact v0 k
  have d2_1 : ∀ k : Fin 512, left.s1.mem "vmul" k.val = right.s1.mem "candidate_vmul" k.val := by
    intro k
    exact v1 k
  have v2 : ∀ k : Fin 512, left.s2.mem "vsub" k.val = right.s2.mem "candidate_vsub" k.val := by
    intro k
    exact stage2_same_run M left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 d2_0 d2_1 k
  have d3_0 : ∀ k : Fin 512, left.s2.mem "vsub" k.val = right.s2.mem "candidate_vsub" k.val := by
    intro k
    exact v2 k
  have v3 : ∀ k : Fin 512, left.s3.mem "vsign" k.val = right.s3.mem "candidate_vsign" k.val := by
    intro k
    exact stage3_same_run M lt hlt left.s2 right.s2 left.s3 right.s3 left.h3 right.h3 d3_0 k
  have d4_0 : ∀ k : Fin 512, left.s3.mem "vsign" k.val = right.s3.mem "candidate_vsign" k.val := by
    intro k
    exact v3 k
  have v4 : ∀ k : Fin 512, left.s4.mem "vmul_1" k.val = right.s4.mem "candidate_vmul_1" k.val := by
    intro k
    exact stage4_same_run M left.s3 right.s3 left.s4 right.s4 left.h4 right.h4 d4_0 k
  have d5_0 : ∀ k : Fin 512, left.s4.mem "vmul_1" k.val = right.s4.mem "candidate_vmul_1" k.val := by
    intro k
    exact v4 k
  have v5 : ∀ k : Fin 512, left.s5.mem "vadd" k.val = right.s5.mem "candidate_vadd" k.val := by
    intro k
    exact stage5_same_run M left.s4 right.s4 left.s5 right.s5 left.h5 right.h5 d5_0 k
  have d6_0 : ∀ k : Fin 512, left.s5.mem "vadd" k.val = right.s5.mem "candidate_vadd" k.val := by
    intro k
    exact v5 k
  have v6 : ∀ k : Fin 512, left.s6.mem "out" k.val = right.s6.mem "out" k.val := by
    intro k
    exact stage6_same_run M left.s5 right.s5 left.s6 right.s6 left.h6 right.h6 d6_0 k
  exact v6 i

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vsum_1" else "vsum_1") ∨ 4 ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 512 ≤ offset)
    (h2 : q ≠ (if candidate then "candidate_vsub" else "vsub") ∨ 512 ≤ offset)
    (h3 : q ≠ (if candidate then "candidate_vsign" else "vsign") ∨ 512 ≤ offset)
    (h4 : q ≠ (if candidate then "candidate_vmul_1" else "vmul_1") ∨ 512 ≤ offset)
    (h5 : q ≠ (if candidate then "candidate_vadd" else "vadd") ∨ 512 ≤ offset)
    (h6 : q ≠ "out" ∨ 512 ≤ offset)
    : t.s6.mem q offset = initial.mem q offset := by
  rw [stage6_frame_run M candidate t.s5 t.s6 t.h6 q offset h6,
    stage5_frame_run M candidate t.s4 t.s5 t.h5 q offset h5,
    stage4_frame_run M candidate t.s3 t.s4 t.h4 q offset h4,
    stage3_frame_run M lt hlt candidate t.s2 t.s3 t.h3 q offset h3,
    stage2_frame_run M candidate t.s1 t.s2 t.h2 q offset h2,
    stage1_frame_run M candidate t.s0 t.s1 t.h1 q offset h1,
    stage0_frame_run M candidate initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 4)
    (bounds : RegionName → Nat)
    (hr0 : 512 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vsum_1" else "vsum_1")) (s : State α) :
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
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, natLt, natLe, bop, Region.cast, Option.bind,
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

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 512)
    (bounds : RegionName → Nat)
    (hr0 : 512 ≤ bounds "input0")
    (hw : n ≤ bounds (if candidate then "candidate_vmul" else "vmul")) (s : State α) :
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage2_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 512)
    (bounds : RegionName → Nat)
    (hr0 : 4 ≤ bounds (if candidate then "candidate_vsum_1" else "vsum_1"))
    (hr1 : 512 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hw : n ≤ bounds (if candidate then "candidate_vsub" else "vsub")) (s : State α) :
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
      | (refine Nat.lt_of_lt_of_le ?_ hr1; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage3_safe {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool) (n : Nat) (bounded : n ≤ 512)
    (bounds : RegionName → Nat)
    (hr0 : 512 ≤ bounds (if candidate then "candidate_vsub" else "vsub"))
    (hw : n ≤ bounds (if candidate then "candidate_vsign" else "vsign")) (s : State α) :
    Safety.traceSafeList M bounds (stage3 candidate n).surfaceBody s := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage3, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, numericLt, hlt, natLt, natLe, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, numericLt, hlt, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first | exact True.intro | (intro i; first
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage4_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 512)
    (bounds : RegionName → Nat)
    (hr0 : 512 ≤ bounds (if candidate then "candidate_vsign" else "vsign"))
    (hw : n ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1")) (s : State α) :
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

theorem stage5_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 512)
    (bounds : RegionName → Nat)
    (hr0 : 512 ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vadd" else "vadd")) (s : State α) :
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem stage6_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 512)
    (bounds : RegionName → Nat)
    (hr0 : 512 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (hw : n ≤ bounds "out") (s : State α) :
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
      | (refine Nat.lt_of_lt_of_le ?_ hr0; first | (have hi := i.isLt; omega) | (have hi := i.1.isLt; have hj := i.2.1.isLt; omega))
      | exact Nat.lt_of_lt_of_le i.isLt hw)

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt) (candidate : Bool)
    (bounds : RegionName → Nat)
    (hx0 : 512 ≤ bounds "input0")
    (h0 : 4 ≤ bounds (if candidate then "candidate_vsum_1" else "vsum_1"))
    (h1 : 512 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (h2 : 512 ≤ bounds (if candidate then "candidate_vsub" else "vsub"))
    (h3 : 512 ≤ bounds (if candidate then "candidate_vsign" else "vsign"))
    (h4 : 512 ≤ bounds (if candidate then "candidate_vmul_1" else "vmul_1"))
    (h5 : 512 ≤ bounds (if candidate then "candidate_vadd" else "vadd"))
    (h6 : 512 ≤ bounds "out")
    (initial : State α) (chain : Trace M candidate initial) :
    Safety.traceSafeList M bounds (source candidate).surfaceBody initial := by
  rw [source_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 4 (by decide) bounds hx0 h0 initial, ?_⟩
  intro t0 hrun0
  have e0 : t0 = chain.s0 := Option.some.inj (hrun0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate 512 (by decide) bounds hx0 h1 chain.s0, ?_⟩
  intro t1 hrun1
  have e1 : t1 = chain.s1 := Option.some.inj (hrun1.symm.trans chain.h1)
  subst t1
  rw [Safety.traceSafeList_append]
  refine ⟨stage2_safe M candidate 512 (by decide) bounds h0 h1 h2 chain.s1, ?_⟩
  intro t2 hrun2
  have e2 : t2 = chain.s2 := Option.some.inj (hrun2.symm.trans chain.h2)
  subst t2
  rw [Safety.traceSafeList_append]
  refine ⟨stage3_safe M lt hlt candidate 512 (by decide) bounds h2 h3 chain.s2, ?_⟩
  intro t3 hrun3
  have e3 : t3 = chain.s3 := Option.some.inj (hrun3.symm.trans chain.h3)
  subst t3
  rw [Safety.traceSafeList_append]
  refine ⟨stage4_safe M candidate 512 (by decide) bounds h3 h4 chain.s3, ?_⟩
  intro t4 hrun4
  have e4 : t4 = chain.s4 := Option.some.inj (hrun4.symm.trans chain.h4)
  subst t4
  rw [Safety.traceSafeList_append]
  refine ⟨stage5_safe M candidate 512 (by decide) bounds h4 h5 chain.s4, ?_⟩
  intro t5 hrun5
  have e5 : t5 = chain.s5 := Option.some.inj (hrun5.symm.trans chain.h5)
  subst t5
  exact stage6_safe M candidate 512 (by decide) bounds h5 h6 chain.s5

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.real,[512],"input0"⟩]
  outputs := [⟨.real,[512],"out"⟩]
  scratch := [⟨.real,[4],"vsum_1"⟩,
    ⟨.real,[512],"vmul"⟩,
    ⟨.real,[512],"vsub"⟩,
    ⟨.real,[512],"vsign"⟩,
    ⟨.real,[512],"vmul_1"⟩,
    ⟨.real,[512],"vadd"⟩,
    ⟨.real,[4],"candidate_vsum_1"⟩,
    ⟨.real,[512],"candidate_vmul"⟩,
    ⟨.real,[512],"candidate_vsub"⟩,
    ⟨.real,[512],"candidate_vsign"⟩,
    ⟨.real,[512],"candidate_vmul_1"⟩,
    ⟨.real,[512],"candidate_vadd"⟩]
  buffers := ["input0", "out", "vsum_1", "vmul", "vsub", "vsign", "vmul_1", "vadd", "candidate_vsum_1", "candidate_vmul", "candidate_vsub", "candidate_vsign", "candidate_vmul_1", "candidate_vadd"]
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
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (lt : α → α → Bool)
    (hlt : M.compareLt none .real = some lt)
    (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) := by
  intro vals _ bounds boundedIO initial _
  change (io α).InBounds bounds vals at boundedIO
  have hx0 : 512 ≤ bounds "input0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "input0" := boundedIO.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 512 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h0 : 4 ≤ bounds "vsum_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [4] (i,PUnit.unit) < bounds "vsum_1" := boundedIO.2.2.2 (0 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h1 : 512 ≤ bounds "vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "vmul" := boundedIO.2.2.2 (1 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h2 : 512 ≤ bounds "vsub" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "vsub" := boundedIO.2.2.2 (2 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h3 : 512 ≤ bounds "vsign" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "vsign" := boundedIO.2.2.2 (3 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h4 : 512 ≤ bounds "vmul_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "vmul_1" := boundedIO.2.2.2 (4 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h5 : 512 ≤ bounds "vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "vadd" := boundedIO.2.2.2 (5 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h6 : 4 ≤ bounds "candidate_vsum_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [4] (i,PUnit.unit) < bounds "candidate_vsum_1" := boundedIO.2.2.2 (6 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h7 : 512 ≤ bounds "candidate_vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "candidate_vmul" := boundedIO.2.2.2 (7 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h8 : 512 ≤ bounds "candidate_vsub" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "candidate_vsub" := boundedIO.2.2.2 (8 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h9 : 512 ≤ bounds "candidate_vsign" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "candidate_vsign" := boundedIO.2.2.2 (9 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h10 : 512 ≤ bounds "candidate_vmul_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "candidate_vmul_1" := boundedIO.2.2.2 (10 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h11 : 512 ≤ bounds "candidate_vadd" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [512] (i,PUnit.unit) < bounds "candidate_vadd" := boundedIO.2.2.2 (11 : Fin 12) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := source Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (Trace M Bool.false seed) := ⟨trace M lt hlt Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty (Trace M Bool.true seed) := ⟨trace M lt hlt Bool.true seed⟩
  refine ⟨?_, ?_, left.s6, right.s6, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M lt hlt Bool.false bounds hx0 h0 h1 h2 h3 h4 h5 hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M lt hlt Bool.true bounds hx0 h6 h7 h8 h9 h10 h11 hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s6.mem "out" (TileShape.linearIndex [512] j)) =
      mapCell id (right.s6.mem "out" (TileShape.linearIndex [512] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (trace_same_output M lt hlt seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 512) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := 4) q "vsum_1" offset fun i => by
      have h : q ≠ "vsum_1" ∨ offset ≠ TileShape.linearIndex [4] (i,PUnit.unit) := outside.2 (0 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := 512) q "vmul" offset fun i => by
      have h : q ≠ "vmul" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (1 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := 512) q "vsub" offset fun i => by
      have h : q ≠ "vsub" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (2 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := 512) q "vsign" offset fun i => by
      have h : q ≠ "vsign" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (3 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o4 := outside_of_lanes (n := 512) q "vmul_1" offset fun i => by
      have h : q ≠ "vmul_1" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (4 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o5 := outside_of_lanes (n := 512) q "vadd" offset fun i => by
      have h : q ≠ "vadd" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (5 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M lt hlt Bool.false seed left q offset o0 o1 o2 o3 o4 o5 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 512) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o6 := outside_of_lanes (n := 4) q "candidate_vsum_1" offset fun i => by
      have h : q ≠ "candidate_vsum_1" ∨ offset ≠ TileShape.linearIndex [4] (i,PUnit.unit) := outside.2 (6 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o7 := outside_of_lanes (n := 512) q "candidate_vmul" offset fun i => by
      have h : q ≠ "candidate_vmul" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (7 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o8 := outside_of_lanes (n := 512) q "candidate_vsub" offset fun i => by
      have h : q ≠ "candidate_vsub" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (8 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o9 := outside_of_lanes (n := 512) q "candidate_vsign" offset fun i => by
      have h : q ≠ "candidate_vsign" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (9 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o10 := outside_of_lanes (n := 512) q "candidate_vmul_1" offset fun i => by
      have h : q ≠ "candidate_vmul_1" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (10 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o11 := outside_of_lanes (n := 512) q "candidate_vadd" offset fun i => by
      have h : q ≠ "candidate_vadd" ∨ offset ≠ TileShape.linearIndex [512] (i,PUnit.unit) := outside.2 (11 : Fin 12) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M lt hlt Bool.true seed right q offset o6 o7 o8 o9 o10 o11 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.ExpertBiasUpdate
