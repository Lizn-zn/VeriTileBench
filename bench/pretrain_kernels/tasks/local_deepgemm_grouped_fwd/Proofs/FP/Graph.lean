import bench.support.FP.DenseTile

/-! Full safe execution equivalence of the unchanged source graphs. Each source
stage and the complete IO is connected to the task by definitional equality.
Optional dot support is explicit, with original dtype, options and order. -/
namespace VeriTile.Triton.FP.DeepGemmGroupedForward
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vmm_ptr : RegionName := if candidate then "candidate_vmm" else "vmm"
  let vmm_1_ptr : RegionName := if candidate then "candidate_vmm_1" else "vmm_1"
  let vcat_ptr : RegionName := if candidate then "candidate_vcat" else "vcat"
  triton {
    r0_z = tl.arange($(2621440))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(1310720)) % $(2)) * $(1310720)) + (((r0_z / $(2048)) % $(640)) * $(2048)) + (r0_z % $(2048))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(2621440)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
    r1_row = tl.arange($(128))
    r1_col = tl.arange($(640))
    r1_lane = tl.arange($(2048))
    r1_left = tl.load($(input0_ptr) + (((r1_row[:, None] % $(256)) * $(2048)) + (r1_lane[None, :] % $(2048))), dtype=tl.bfloat16)
    r1_right = tl.load($(vmul_ptr) + (((r1_col[None, :] % $(640)) * $(2048)) + (r1_lane[:, None] % $(2048))), dtype=tl.bfloat16)
    r1_value = tl.dot(r1_left, r1_right)
    r1_value = r1_value.to(tl.bfloat16)
    tl.store($(vmm_ptr) + ((r1_row[:, None] * $(640)) + r1_col[None, :]), r1_value)
    r2_row = tl.arange($(128))
    r2_col = tl.arange($(640))
    r2_lane = tl.arange($(2048))
    r2_left = tl.load($(input0_ptr) + ((((r2_row[:, None] + $(128)) % $(256)) * $(2048)) + (r2_lane[None, :] % $(2048))), dtype=tl.bfloat16)
    r2_right = tl.load($(vmul_ptr) + (((r2_col[None, :] % $(640)) * $(2048)) + (r2_lane[:, None] % $(2048)) + $(1310720)), dtype=tl.bfloat16)
    r2_value = tl.dot(r2_left, r2_right)
    r2_value = r2_value.to(tl.bfloat16)
    tl.store($(vmm_1_ptr) + ((r2_row[:, None] * $(640)) + r2_col[None, :]), r2_value)
    r3_z = tl.arange($(163840))
    r3_value = tl.where(((r3_z / $(640)) % $(256)) < $(128), tl.load($(vmm_ptr) + ((((((r3_z / $(640)) % $(256)) - $(0)) % $(128)) * $(640)) + (r3_z % $(640))), dtype=tl.bfloat16), tl.load($(vmm_1_ptr) + ((((((r3_z / $(640)) % $(256)) - $(128)) % $(128)) * $(640)) + (r3_z % $(640))), dtype=tl.bfloat16))
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(163840)])
    tl.store($(vcat_ptr) + r3_z, r3_value)
    z = tl.arange($(163840))
    value = tl.load($(vcat_ptr) + ((((z / $(640)) % $(256)) * $(640)) + (z % $(640))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(163840)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  triton {
    r0_z = tl.arange($(n))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(1310720)) % $(2)) * $(1310720)) + (((r0_z / $(2048)) % $(640)) * $(2048)) + (r0_z % $(2048))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
  }

def stage0Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) : {t : State α // run M (stage0 candidate n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage0, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage1 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vmm_ptr : RegionName := if candidate then "candidate_vmm" else "vmm"
  triton {
    r1_row = tl.arange($(n))
    r1_col = tl.arange($(640))
    r1_lane = tl.arange($(2048))
    r1_left = tl.load($(input0_ptr) + (((r1_row[:, None] % $(256)) * $(2048)) + (r1_lane[None, :] % $(2048))), dtype=tl.bfloat16)
    r1_right = tl.load($(vmul_ptr) + (((r1_col[None, :] % $(640)) * $(2048)) + (r1_lane[:, None] % $(2048))), dtype=tl.bfloat16)
    r1_value = tl.dot(r1_left, r1_right)
    r1_value = r1_value.to(tl.bfloat16)
    tl.store($(vmm_ptr) + ((r1_row[:, None] * $(640)) + r1_col[None, :]), r1_value)
  }

abbrev DotFn1 (α : Type) (n : Nat) :=
  Values α .bf16 [n,2048] → Values α .bf16 [2048,640] → Values α .fp32 [n,640]

def DotSupported1 {α : Type} (M : Algebra α) (n : Nat) (f : DotFn1 α n) : Prop :=
  ∀ a b, M.dotTyped none .bf16 .bf16 .fp32 {} (batch := []) (m := n) (k := 2048) (n := 640) a b = some (f a b)

def stage1Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (dot1 : DotFn1 α n) (hdot1 : DotSupported1 M n dot1)
    (initial : State α) : {t : State α // run M (stage1 candidate n).surfaceBody initial = some t} := by
  unfold DotSupported1 at hdot1
  refine ⟨?_, ?_⟩
  swap
  simp [stage1, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs, hdot1]
  rfl

def stage2 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vmm_1_ptr : RegionName := if candidate then "candidate_vmm_1" else "vmm_1"
  triton {
    r2_row = tl.arange($(n))
    r2_col = tl.arange($(640))
    r2_lane = tl.arange($(2048))
    r2_left = tl.load($(input0_ptr) + ((((r2_row[:, None] + $(128)) % $(256)) * $(2048)) + (r2_lane[None, :] % $(2048))), dtype=tl.bfloat16)
    r2_right = tl.load($(vmul_ptr) + (((r2_col[None, :] % $(640)) * $(2048)) + (r2_lane[:, None] % $(2048)) + $(1310720)), dtype=tl.bfloat16)
    r2_value = tl.dot(r2_left, r2_right)
    r2_value = r2_value.to(tl.bfloat16)
    tl.store($(vmm_1_ptr) + ((r2_row[:, None] * $(640)) + r2_col[None, :]), r2_value)
  }

abbrev DotFn2 (α : Type) (n : Nat) :=
  Values α .bf16 [n,2048] → Values α .bf16 [2048,640] → Values α .fp32 [n,640]

def DotSupported2 {α : Type} (M : Algebra α) (n : Nat) (f : DotFn2 α n) : Prop :=
  ∀ a b, M.dotTyped none .bf16 .bf16 .fp32 {} (batch := []) (m := n) (k := 2048) (n := 640) a b = some (f a b)

def stage2Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (dot2 : DotFn2 α n) (hdot2 : DotSupported2 M n dot2)
    (initial : State α) : {t : State α // run M (stage2 candidate n).surfaceBody initial = some t} := by
  unfold DotSupported2 at hdot2
  refine ⟨?_, ?_⟩
  swap
  simp [stage2, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs, hdot2]
  rfl

def stage3 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let vmm_ptr : RegionName := if candidate then "candidate_vmm" else "vmm"
  let vmm_1_ptr : RegionName := if candidate then "candidate_vmm_1" else "vmm_1"
  let vcat_ptr : RegionName := if candidate then "candidate_vcat" else "vcat"
  triton {
    r3_z = tl.arange($(n))
    r3_value = tl.where(((r3_z / $(640)) % $(256)) < $(128), tl.load($(vmm_ptr) + ((((((r3_z / $(640)) % $(256)) - $(0)) % $(128)) * $(640)) + (r3_z % $(640))), dtype=tl.bfloat16), tl.load($(vmm_1_ptr) + ((((((r3_z / $(640)) % $(256)) - $(128)) % $(128)) * $(640)) + (r3_z % $(640))), dtype=tl.bfloat16))
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vcat_ptr) + r3_z, r3_value)
  }

def stage3Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) : {t : State α // run M (stage3 candidate n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage3, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage4 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vcat_ptr : RegionName := if candidate then "candidate_vcat" else "vcat"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vcat_ptr) + ((((z / $(640)) % $(256)) * $(640)) + (z % $(640))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def stage4Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) : {t : State α // run M (stage4 candidate n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage4, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

theorem source_stages (candidate : Bool) :
    (source candidate).surfaceBody =
      (stage0 candidate 2621440).surfaceBody ++ ((stage1 candidate 128).surfaceBody ++ ((stage2 candidate 128).surfaceBody ++ ((stage3 candidate 163840).surfaceBody ++ ((stage4 candidate 163840).surfaceBody)))) := by rfl

theorem read_bound_0_0 (n : Nat) (bounded : n ≤ 2621440) (i : Fin n) : ((((i.val / 1310720) % 2) * 1310720) + (((i.val / 2048) % 640) * 2048) + (i.val % 2048)) < 2621440 := by
  have hi := i.isLt
  omega

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    (stage0Execution M candidate n initial).val.mem q offset = initial.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 2621440)
    (left right : State α)
    (hr0 : ∀ i : Fin 2621440, left.mem "parameter0" i.val = right.mem "parameter0" i.val) (i : Fin (n)) :
    (stage0Execution M Bool.false n left).val.mem "vmul" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vmul" i.val := by
  have r0 : left.mem "parameter0" (((((i.val / 1310720) % 2) * 1310720) + (((i.val / 2048) % 640) * 2048) + (i.val % 2048))) = right.mem "parameter0" (((((i.val / 1310720) % 2) * 1310720) + (((i.val / 2048) % 640) * 2048) + (i.val % 2048))) := hr0 ⟨_,read_bound_0_0 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul" _ _ i.val i.isLt, dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, r0]

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (candidate : Bool)
    (a b : State α) (executed : run M (stage0 candidate n).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage0Execution M candidate n a).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate n a).property)
  rw [eq]
  exact stage0_frame M candidate n a q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 2621440)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true n).surfaceBody right = some rout)
    (hr0 : ∀ i : Fin 2621440, left.mem "parameter0" i.val = right.mem "parameter0" i.val)
    (i : Fin (n)) : lout.mem "vmul" i.val = rout.mem "candidate_vmul" i.val := by
  have el : lout = (stage0Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false n left).property)
  have er : rout = (stage0Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true n right).property)
  rw [el,er]
  exact stage0_same M n bounded left right hr0 i

theorem read_bound_1_0 (n : Nat) (bounded : n ≤ 128) (a : TileIndex [n,2048]) : (((a.1.val % 256) * 2048) + (a.2.1.val % 2048)) < 524288 := by
  have hi := a.1.isLt
  have hk := a.2.1.isLt
  omega

theorem read_bound_1_1 (n : Nat) (bounded : n ≤ 128) (a : TileIndex [2048,640]) : (((a.2.1.val % 640) * 2048) + (a.1.val % 2048)) < 2621440 := by
  have hi := a.1.isLt
  have hk := a.2.1.isLt
  omega

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (dot1 : DotFn1 α n) (hdot1 : DotSupported1 M n dot1)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm" else "vmm") ∨ n * 640 ≤ offset) :
    (stage1Execution M candidate n dot1 hdot1 initial).val.mem q offset = initial.mem q offset := by
  cases candidate
  all_goals
    simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact DenseTile.matrix_frame n 640 _ _ _ q offset outside

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 128) (dot1 : DotFn1 α n) (hdot1 : DotSupported1 M n dot1)
    (left right : State α)
    (hr0 : ∀ i : Fin 524288, left.mem "input0" i.val = right.mem "input0" i.val)
    (hr1 : ∀ i : Fin 2621440, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin (n * 640)) :
    (stage1Execution M Bool.false n dot1 hdot1 left).val.mem "vmm" i.val =
      (stage1Execution M Bool.true n dot1 hdot1 right).val.mem "candidate_vmm" i.val := by
  have r0 (a : TileIndex [n,2048]) : left.mem "input0" ((((a.1.val % 256) * 2048) + (a.2.1.val % 2048))) = right.mem "input0" ((((a.1.val % 256) * 2048) + (a.2.1.val % 2048))) := hr0 ⟨_,read_bound_1_0 n bounded a⟩
  have r1 (a : TileIndex [2048,640]) : left.mem "vmul" ((((a.2.1.val % 640) * 2048) + (a.1.val % 2048))) = right.mem "candidate_vmul" ((((a.2.1.val % 640) * 2048) + (a.1.val % 2048))) := hr1 ⟨_,read_bound_1_1 n bounded a⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [DenseTile.matrix_at_explicit n 640 "vmm" _ _ i.val i.isLt, DenseTile.matrix_at_explicit n 640 "candidate_vmm" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (dot1 : DotFn1 α n) (hdot1 : DotSupported1 M n dot1) (candidate : Bool)
    (a b : State α) (executed : run M (stage1 candidate n).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm" else "vmm") ∨ n * 640 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage1Execution M candidate n dot1 hdot1 a).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate n dot1 hdot1 a).property)
  rw [eq]
  exact stage1_frame M candidate n dot1 hdot1 a q offset outside

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 128) (dot1 : DotFn1 α n) (hdot1 : DotSupported1 M n dot1)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true n).surfaceBody right = some rout)
    (hr0 : ∀ i : Fin 524288, left.mem "input0" i.val = right.mem "input0" i.val)
    (hr1 : ∀ i : Fin 2621440, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (i : Fin (n * 640)) : lout.mem "vmm" i.val = rout.mem "candidate_vmm" i.val := by
  have el : lout = (stage1Execution M Bool.false n dot1 hdot1 left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false n dot1 hdot1 left).property)
  have er : rout = (stage1Execution M Bool.true n dot1 hdot1 right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true n dot1 hdot1 right).property)
  rw [el,er]
  exact stage1_same M n bounded dot1 hdot1 left right hr0 hr1 i

theorem read_bound_2_0 (n : Nat) (bounded : n ≤ 128) (a : TileIndex [n,2048]) : ((((a.1.val + 128) % 256) * 2048) + (a.2.1.val % 2048)) < 524288 := by
  have hi := a.1.isLt
  have hk := a.2.1.isLt
  omega

theorem read_bound_2_1 (n : Nat) (bounded : n ≤ 128) (a : TileIndex [2048,640]) : (((a.2.1.val % 640) * 2048) + (a.1.val % 2048) + 1310720) < 2621440 := by
  have hi := a.1.isLt
  have hk := a.2.1.isLt
  omega

theorem stage2_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (dot2 : DotFn2 α n) (hdot2 : DotSupported2 M n dot2)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm_1" else "vmm_1") ∨ n * 640 ≤ offset) :
    (stage2Execution M candidate n dot2 hdot2 initial).val.mem q offset = initial.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact DenseTile.matrix_frame n 640 _ _ _ q offset outside

theorem stage2_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 128) (dot2 : DotFn2 α n) (hdot2 : DotSupported2 M n dot2)
    (left right : State α)
    (hr0 : ∀ i : Fin 524288, left.mem "input0" i.val = right.mem "input0" i.val)
    (hr1 : ∀ i : Fin 2621440, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin (n * 640)) :
    (stage2Execution M Bool.false n dot2 hdot2 left).val.mem "vmm_1" i.val =
      (stage2Execution M Bool.true n dot2 hdot2 right).val.mem "candidate_vmm_1" i.val := by
  have r0 (a : TileIndex [n,2048]) : left.mem "input0" (((((a.1.val + 128) % 256) * 2048) + (a.2.1.val % 2048))) = right.mem "input0" (((((a.1.val + 128) % 256) * 2048) + (a.2.1.val % 2048))) := hr0 ⟨_,read_bound_2_0 n bounded a⟩
  have r1 (a : TileIndex [2048,640]) : left.mem "vmul" ((((a.2.1.val % 640) * 2048) + (a.1.val % 2048) + 1310720)) = right.mem "candidate_vmul" ((((a.2.1.val % 640) * 2048) + (a.1.val % 2048) + 1310720)) := hr1 ⟨_,read_bound_2_1 n bounded a⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [DenseTile.matrix_at_explicit n 640 "vmm_1" _ _ i.val i.isLt, DenseTile.matrix_at_explicit n 640 "candidate_vmm_1" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (dot2 : DotFn2 α n) (hdot2 : DotSupported2 M n dot2) (candidate : Bool)
    (a b : State α) (executed : run M (stage2 candidate n).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm_1" else "vmm_1") ∨ n * 640 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage2Execution M candidate n dot2 hdot2 a).val :=
    Option.some.inj (executed.symm.trans (stage2Execution M candidate n dot2 hdot2 a).property)
  rw [eq]
  exact stage2_frame M candidate n dot2 hdot2 a q offset outside

theorem stage2_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 128) (dot2 : DotFn2 α n) (hdot2 : DotSupported2 M n dot2)
    (left right lout rout : State α)
    (le : run M (stage2 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage2 Bool.true n).surfaceBody right = some rout)
    (hr0 : ∀ i : Fin 524288, left.mem "input0" i.val = right.mem "input0" i.val)
    (hr1 : ∀ i : Fin 2621440, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (i : Fin (n * 640)) : lout.mem "vmm_1" i.val = rout.mem "candidate_vmm_1" i.val := by
  have el : lout = (stage2Execution M Bool.false n dot2 hdot2 left).val :=
    Option.some.inj (le.symm.trans (stage2Execution M Bool.false n dot2 hdot2 left).property)
  have er : rout = (stage2Execution M Bool.true n dot2 hdot2 right).val :=
    Option.some.inj (re.symm.trans (stage2Execution M Bool.true n dot2 hdot2 right).property)
  rw [el,er]
  exact stage2_same M n bounded dot2 hdot2 left right hr0 hr1 i

theorem read_bound_3_0 (n : Nat) (bounded : n ≤ 163840) (i : Fin n) : ((((((i.val / 640) % 256) - 0) % 128) * 640) + (i.val % 640)) < 81920 := by
  have hi := i.isLt
  omega

theorem read_bound_3_1 (n : Nat) (bounded : n ≤ 163840) (i : Fin n) : ((((((i.val / 640) % 256) - 128) % 128) * 640) + (i.val % 640)) < 81920 := by
  have hi := i.isLt
  omega

theorem stage3_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vcat" else "vcat") ∨ n ≤ offset) :
    (stage3Execution M candidate n initial).val.mem q offset = initial.mem q offset := by
  cases candidate
  all_goals
    simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage3_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 163840)
    (left right : State α)
    (hr0 : ∀ i : Fin 81920, left.mem "vmm" i.val = right.mem "candidate_vmm" i.val)
    (hr1 : ∀ i : Fin 81920, left.mem "vmm_1" i.val = right.mem "candidate_vmm_1" i.val) (i : Fin (n)) :
    (stage3Execution M Bool.false n left).val.mem "vcat" i.val =
      (stage3Execution M Bool.true n right).val.mem "candidate_vcat" i.val := by
  have r0 : left.mem "vmm" (((((((i.val / 640) % 256) - 0) % 128) * 640) + (i.val % 640))) = right.mem "candidate_vmm" (((((((i.val / 640) % 256) - 0) % 128) * 640) + (i.val % 640))) := hr0 ⟨_,read_bound_3_0 n bounded i⟩
  have r1 : left.mem "vmm_1" (((((((i.val / 640) % 256) - 128) % 128) * 640) + (i.val % 640))) = right.mem "candidate_vmm_1" (((((((i.val / 640) % 256) - 128) % 128) * 640) + (i.val % 640))) := hr1 ⟨_,read_bound_3_1 n bounded i⟩
  simp only [Nat.sub_zero] at r0 r1
  simp only [stage3Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vcat" _ _ i.val i.isLt, dense_at n "candidate_vcat" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, r0, r1]

theorem stage3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (candidate : Bool)
    (a b : State α) (executed : run M (stage3 candidate n).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vcat" else "vcat") ∨ n ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage3Execution M candidate n a).val :=
    Option.some.inj (executed.symm.trans (stage3Execution M candidate n a).property)
  rw [eq]
  exact stage3_frame M candidate n a q offset outside

theorem stage3_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 163840)
    (left right lout rout : State α)
    (le : run M (stage3 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage3 Bool.true n).surfaceBody right = some rout)
    (hr0 : ∀ i : Fin 81920, left.mem "vmm" i.val = right.mem "candidate_vmm" i.val)
    (hr1 : ∀ i : Fin 81920, left.mem "vmm_1" i.val = right.mem "candidate_vmm_1" i.val)
    (i : Fin (n)) : lout.mem "vcat" i.val = rout.mem "candidate_vcat" i.val := by
  have el : lout = (stage3Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage3Execution M Bool.false n left).property)
  have er : rout = (stage3Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage3Execution M Bool.true n right).property)
  rw [el,er]
  exact stage3_same M n bounded left right hr0 hr1 i

theorem read_bound_4_0 (n : Nat) (bounded : n ≤ 163840) (i : Fin n) : ((((i.val / 640) % 256) * 640) + (i.val % 640)) < 163840 := by
  have hi := i.isLt
  omega

theorem stage4_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage4Execution M candidate n initial).val.mem q offset = initial.mem q offset := by
  cases candidate
  all_goals
    simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage4_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 163840)
    (left right : State α)
    (hr0 : ∀ i : Fin 163840, left.mem "vcat" i.val = right.mem "candidate_vcat" i.val) (i : Fin (n)) :
    (stage4Execution M Bool.false n left).val.mem "out" i.val =
      (stage4Execution M Bool.true n right).val.mem "out" i.val := by
  have r0 : left.mem "vcat" (((((i.val / 640) % 256) * 640) + (i.val % 640))) = right.mem "candidate_vcat" (((((i.val / 640) % 256) * 640) + (i.val % 640))) := hr0 ⟨_,read_bound_4_0 n bounded i⟩
  simp only [Nat.sub_zero] at r0
  simp only [stage4Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, r0]

theorem stage4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (candidate : Bool)
    (a b : State α) (executed : run M (stage4 candidate n).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage4Execution M candidate n a).val :=
    Option.some.inj (executed.symm.trans (stage4Execution M candidate n a).property)
  rw [eq]
  exact stage4_frame M candidate n a q offset outside

theorem stage4_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 163840)
    (left right lout rout : State α)
    (le : run M (stage4 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage4 Bool.true n).surfaceBody right = some rout)
    (hr0 : ∀ i : Fin 163840, left.mem "vcat" i.val = right.mem "candidate_vcat" i.val)
    (i : Fin (n)) : lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage4Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage4Execution M Bool.false n left).property)
  have er : rout = (stage4Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage4Execution M Bool.true n right).property)
  rw [el,er]
  exact stage4_same M n bounded left right hr0 i

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  s3 : State α
  s4 : State α
  h0 : run M (stage0 candidate 2621440).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 128).surfaceBody s0 = some s1
  h2 : run M (stage2 candidate 128).surfaceBody s1 = some s2
  h3 : run M (stage3 candidate 163840).surfaceBody s2 = some s3
  h4 : run M (stage4 candidate 163840).surfaceBody s3 = some s4

def trace {α : Type} [Inhabited α] (M : Algebra α)
    (dot1 : DotFn1 α 128) (hdot1 : DotSupported1 M 128 dot1)
    (dot2 : DotFn2 α 128) (hdot2 : DotSupported2 M 128 dot2)
    (candidate : Bool) (initial : State α) : Trace M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 2621440 initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 128 dot1 hdot1 s0
  obtain ⟨s2,h2⟩ := stage2Execution M candidate 128 dot2 hdot2 s1
  obtain ⟨s3,h3⟩ := stage3Execution M candidate 163840 s2
  obtain ⟨s4,h4⟩ := stage4Execution M candidate 163840 s3
  exact ⟨s0,s1,s2,s3,s4,h0,h1,h2,h3,h4⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) :
    run M (source candidate).surfaceBody initial = some t.s4 := by
  rw [source_stages]
  rw [run_append,t.h0]
  simp only [Option.bind_some]
  rw [run_append,t.h1]
  simp only [Option.bind_some]
  rw [run_append,t.h2]
  simp only [Option.bind_some]
  rw [run_append,t.h3]
  simp only [Option.bind_some]
  exact t.h4

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α)
    (dot1 : DotFn1 α 128) (hdot1 : DotSupported1 M 128 dot1)
    (dot2 : DotFn2 α 128) (hdot2 : DotSupported2 M 128 dot2)
    (initial : State α) (left : Trace M Bool.false initial) (right : Trace M Bool.true initial) (i : Fin 163840) :
    left.s4.mem "out" i.val = right.s4.mem "out" i.val := by
  have d0_0 : ∀ k : Fin 2621440, initial.mem "parameter0" k.val = initial.mem "parameter0" k.val := by
    intro k
    rfl
  have v0 : ∀ k : Fin 2621440, left.s0.mem "vmul" k.val = right.s0.mem "candidate_vmul" k.val := by
    intro k
    exact stage0_same_run M 2621440 (by decide) initial initial left.s0 right.s0 left.h0 right.h0 d0_0 k
  have d1_0 : ∀ k : Fin 524288, left.s0.mem "input0" k.val = right.s0.mem "input0" k.val := by
    intro k
    rw [stage0_frame_run M 2621440 Bool.false initial left.s0 left.h0 "input0" k.val (Or.inl (by decide)),
      stage0_frame_run M 2621440 Bool.true initial right.s0 right.h0 "input0" k.val (Or.inl (by decide))]
  have d1_1 : ∀ k : Fin 2621440, left.s0.mem "vmul" k.val = right.s0.mem "candidate_vmul" k.val := by
    intro k
    exact v0 k
  have v1 : ∀ k : Fin 81920, left.s1.mem "vmm" k.val = right.s1.mem "candidate_vmm" k.val := by
    intro k
    exact stage1_same_run M 128 (by decide) dot1 hdot1 left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 d1_0 d1_1 k
  have d2_0 : ∀ k : Fin 524288, left.s1.mem "input0" k.val = right.s1.mem "input0" k.val := by
    intro k
    rw [stage1_frame_run M 128 dot1 hdot1 Bool.false left.s0 left.s1 left.h1 "input0" k.val (Or.inl (by decide)),
      stage1_frame_run M 128 dot1 hdot1 Bool.true right.s0 right.s1 right.h1 "input0" k.val (Or.inl (by decide)),
      stage0_frame_run M 2621440 Bool.false initial left.s0 left.h0 "input0" k.val (Or.inl (by decide)),
      stage0_frame_run M 2621440 Bool.true initial right.s0 right.h0 "input0" k.val (Or.inl (by decide))]
  have d2_1 : ∀ k : Fin 2621440, left.s1.mem "vmul" k.val = right.s1.mem "candidate_vmul" k.val := by
    intro k
    rw [stage1_frame_run M 128 dot1 hdot1 Bool.false left.s0 left.s1 left.h1 "vmul" k.val (Or.inl (by decide)),
      stage1_frame_run M 128 dot1 hdot1 Bool.true right.s0 right.s1 right.h1 "candidate_vmul" k.val (Or.inl (by decide))]
    exact v0 k
  have v2 : ∀ k : Fin 81920, left.s2.mem "vmm_1" k.val = right.s2.mem "candidate_vmm_1" k.val := by
    intro k
    exact stage2_same_run M 128 (by decide) dot2 hdot2 left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 d2_0 d2_1 k
  have d3_0 : ∀ k : Fin 81920, left.s2.mem "vmm" k.val = right.s2.mem "candidate_vmm" k.val := by
    intro k
    rw [stage2_frame_run M 128 dot2 hdot2 Bool.false left.s1 left.s2 left.h2 "vmm" k.val (Or.inl (by decide)),
      stage2_frame_run M 128 dot2 hdot2 Bool.true right.s1 right.s2 right.h2 "candidate_vmm" k.val (Or.inl (by decide))]
    exact v1 k
  have d3_1 : ∀ k : Fin 81920, left.s2.mem "vmm_1" k.val = right.s2.mem "candidate_vmm_1" k.val := by
    intro k
    exact v2 k
  have v3 : ∀ k : Fin 163840, left.s3.mem "vcat" k.val = right.s3.mem "candidate_vcat" k.val := by
    intro k
    exact stage3_same_run M 163840 (by decide) left.s2 right.s2 left.s3 right.s3 left.h3 right.h3 d3_0 d3_1 k
  have d4_0 : ∀ k : Fin 163840, left.s3.mem "vcat" k.val = right.s3.mem "candidate_vcat" k.val := by
    intro k
    exact v3 k
  have v4 : ∀ k : Fin 163840, left.s4.mem "out" k.val = right.s4.mem "out" k.val := by
    intro k
    exact stage4_same_run M 163840 (by decide) left.s3 right.s3 left.s4 right.s4 left.h4 right.h4 d4_0 k
  exact v4 i

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α)
    (dot1 : DotFn1 α 128) (hdot1 : DotSupported1 M 128 dot1)
    (dot2 : DotFn2 α 128) (hdot2 : DotSupported2 M 128 dot2)
    (candidate : Bool) (initial : State α) (t : Trace M candidate initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 2621440 ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vmm" else "vmm") ∨ 81920 ≤ offset)
    (h2 : q ≠ (if candidate then "candidate_vmm_1" else "vmm_1") ∨ 81920 ≤ offset)
    (h3 : q ≠ (if candidate then "candidate_vcat" else "vcat") ∨ 163840 ≤ offset)
    (h4 : q ≠ "out" ∨ 163840 ≤ offset)
    : t.s4.mem q offset = initial.mem q offset := by
  rw [stage4_frame_run M 163840 candidate t.s3 t.s4 t.h4 q offset h4,
    stage3_frame_run M 163840 candidate t.s2 t.s3 t.h3 q offset h3,
    stage2_frame_run M 128 dot2 hdot2 candidate t.s1 t.s2 t.h2 q offset h2,
    stage1_frame_run M 128 dot1 hdot1 candidate t.s0 t.s1 t.h1 q offset h1,
    stage0_frame_run M 2621440 candidate initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 2621440)
    (bounds : RegionName → Nat)
    (hr0 : 2621440 ≤ bounds "parameter0")
    (hw : n ≤ bounds (if candidate then "candidate_vmul" else "vmul")) (initial : State α) :
    Safety.traceSafeList M bounds (stage0 candidate n).surfaceBody initial := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage0, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | omega
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; omega))

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 128) (dot1 : DotFn1 α n) (hdot1 : DotSupported1 M n dot1)
    (bounds : RegionName → Nat)
    (hr0 : 524288 ≤ bounds "input0")
    (hr1 : 2621440 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hw : n * 640 ≤ bounds (if candidate then "candidate_vmm" else "vmm")) (initial : State α) :
    Safety.traceSafeList M bounds (stage1 candidate n).surfaceBody initial := by
  unfold DotSupported1 at hdot1
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage1, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod, hdot1]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs, hdot1]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | omega
      | (intro i k; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega))
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; omega))

theorem stage2_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 128) (dot2 : DotFn2 α n) (hdot2 : DotSupported2 M n dot2)
    (bounds : RegionName → Nat)
    (hr0 : 524288 ≤ bounds "input0")
    (hr1 : 2621440 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hw : n * 640 ≤ bounds (if candidate then "candidate_vmm_1" else "vmm_1")) (initial : State α) :
    Safety.traceSafeList M bounds (stage2 candidate n).surfaceBody initial := by
  unfold DotSupported2 at hdot2
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage2, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod, hdot2]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs, hdot2]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | omega
      | (intro i k; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega))
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; omega))

theorem stage3_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 163840)
    (bounds : RegionName → Nat)
    (hr0 : 81920 ≤ bounds (if candidate then "candidate_vmm" else "vmm"))
    (hr1 : 81920 ≤ bounds (if candidate then "candidate_vmm_1" else "vmm_1"))
    (hw : n ≤ bounds (if candidate then "candidate_vcat" else "vcat")) (initial : State α) :
    Safety.traceSafeList M bounds (stage3 candidate n).surfaceBody initial := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage3, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | omega
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hr1; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; omega))

theorem stage4_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat) (bounded : n ≤ 163840)
    (bounds : RegionName → Nat)
    (hr0 : 163840 ≤ bounds (if candidate then "candidate_vcat" else "vcat"))
    (hw : n ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList M bounds (stage4 candidate n).surfaceBody initial := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage4, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | omega
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hr0; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; omega))

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α)
    (dot1 : DotFn1 α 128) (hdot1 : DotSupported1 M 128 dot1)
    (dot2 : DotFn2 α 128) (hdot2 : DotSupported2 M 128 dot2)
    (candidate : Bool) (bounds : RegionName → Nat)
    (hx0 : 2621440 ≤ bounds "parameter0")
    (hx1 : 524288 ≤ bounds "input0")
    (h0 : 2621440 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (h1 : 81920 ≤ bounds (if candidate then "candidate_vmm" else "vmm"))
    (h2 : 81920 ≤ bounds (if candidate then "candidate_vmm_1" else "vmm_1"))
    (h3 : 163840 ≤ bounds (if candidate then "candidate_vcat" else "vcat"))
    (h4 : 163840 ≤ bounds "out")
    (initial : State α) (chain : Trace M candidate initial) :
    Safety.traceSafeList M bounds (source candidate).surfaceBody initial := by
  rw [source_stages]
  rw [Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 2621440 (by decide) bounds hx0 h0 initial, ?_⟩
  intro t0 hrun0
  have e0 : t0 = chain.s0 := Option.some.inj (hrun0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate 128 (by decide) dot1 hdot1 bounds hx1 h0 h1 chain.s0, ?_⟩
  intro t1 hrun1
  have e1 : t1 = chain.s1 := Option.some.inj (hrun1.symm.trans chain.h1)
  subst t1
  rw [Safety.traceSafeList_append]
  refine ⟨stage2_safe M candidate 128 (by decide) dot2 hdot2 bounds hx1 h0 h2 chain.s1, ?_⟩
  intro t2 hrun2
  have e2 : t2 = chain.s2 := Option.some.inj (hrun2.symm.trans chain.h2)
  subst t2
  rw [Safety.traceSafeList_append]
  refine ⟨stage3_safe M candidate 163840 (by decide) bounds h1 h2 h3 chain.s2, ?_⟩
  intro t3 hrun3
  have e3 : t3 = chain.s3 := Option.some.inj (hrun3.symm.trans chain.h3)
  subst t3
  exact stage4_safe M candidate 163840 (by decide) bounds h3 h4 chain.s3

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[2621440],"parameter0"⟩, ⟨.bf16,[524288],"input0"⟩]
  outputs := [⟨.bf16,[163840],"out"⟩]
  scratch := [⟨.bf16,[2621440],"vmul"⟩, ⟨.bf16,[81920],"vmm"⟩, ⟨.bf16,[81920],"vmm_1"⟩, ⟨.bf16,[163840],"vcat"⟩, ⟨.bf16,[2621440],"candidate_vmul"⟩, ⟨.bf16,[81920],"candidate_vmm"⟩, ⟨.bf16,[81920],"candidate_vmm_1"⟩, ⟨.bf16,[163840],"candidate_vcat"⟩]
  buffers := ["parameter0", "input0", "out", "vmul", "vmm", "vmm_1", "vcat", "candidate_vmul", "candidate_vmm", "candidate_vmm_1", "candidate_vcat"]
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
    (dot1 : DotFn1 α 128) (hdot1 : DotSupported1 M 128 dot1)
    (dot2 : DotFn2 α 128) (hdot2 : DotSupported2 M 128 dot2)
    (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) := by
  intro vals _ bounds boundedIO initial _
  change (io α).InBounds bounds vals at boundedIO
  have hx0 : 2621440 ≤ bounds "parameter0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [2621440] (i,PUnit.unit) < bounds "parameter0" := boundedIO.2.1 (0 : Fin 2) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hx1 : 524288 ≤ bounds "input0" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [524288] (i,PUnit.unit) < bounds "input0" := boundedIO.2.1 (1 : Fin 2) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 163840 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [163840] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h0 : 2621440 ≤ bounds "vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [2621440] (i,PUnit.unit) < bounds "vmul" := boundedIO.2.2.2 (0 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h1 : 81920 ≤ bounds "vmm" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [81920] (i,PUnit.unit) < bounds "vmm" := boundedIO.2.2.2 (1 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h2 : 81920 ≤ bounds "vmm_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [81920] (i,PUnit.unit) < bounds "vmm_1" := boundedIO.2.2.2 (2 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h3 : 163840 ≤ bounds "vcat" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [163840] (i,PUnit.unit) < bounds "vcat" := boundedIO.2.2.2 (3 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h4 : 2621440 ≤ bounds "candidate_vmul" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [2621440] (i,PUnit.unit) < bounds "candidate_vmul" := boundedIO.2.2.2 (4 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h5 : 81920 ≤ bounds "candidate_vmm" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [81920] (i,PUnit.unit) < bounds "candidate_vmm" := boundedIO.2.2.2 (5 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h6 : 81920 ≤ bounds "candidate_vmm_1" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [81920] (i,PUnit.unit) < bounds "candidate_vmm_1" := boundedIO.2.2.2 (6 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have h7 : 163840 ≤ bounds "candidate_vcat" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [163840] (i,PUnit.unit) < bounds "candidate_vcat" := boundedIO.2.2.2 (7 : Fin 8) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := source Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (Trace M Bool.false seed) := ⟨trace M dot1 hdot1 dot2 hdot2 Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty (Trace M Bool.true seed) := ⟨trace M dot1 hdot1 dot2 hdot2 Bool.true seed⟩
  refine ⟨?_, ?_, left.s4, right.s4, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M dot1 hdot1 dot2 hdot2 Bool.false bounds hx0 hx1 h0 h1 h2 h3 hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M dot1 hdot1 dot2 hdot2 Bool.true bounds hx0 hx1 h4 h5 h6 h7 hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s4.mem "out" (TileShape.linearIndex [163840] j)) =
      mapCell id (right.s4.mem "out" (TileShape.linearIndex [163840] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (trace_same_output M dot1 hdot1 dot2 hdot2 seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 163840) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [163840] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := 2621440) q "vmul" offset fun j => by
      have h : q ≠ "vmul" ∨ offset ≠ TileShape.linearIndex [2621440] (j,PUnit.unit) := outside.2 (0 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := 81920) q "vmm" offset fun j => by
      have h : q ≠ "vmm" ∨ offset ≠ TileShape.linearIndex [81920] (j,PUnit.unit) := outside.2 (1 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := 81920) q "vmm_1" offset fun j => by
      have h : q ≠ "vmm_1" ∨ offset ≠ TileShape.linearIndex [81920] (j,PUnit.unit) := outside.2 (2 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := 163840) q "vcat" offset fun j => by
      have h : q ≠ "vcat" ∨ offset ≠ TileShape.linearIndex [163840] (j,PUnit.unit) := outside.2 (3 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M dot1 hdot1 dot2 hdot2 Bool.false seed left q offset o0 o1 o2 o3 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 163840) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [163840] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o4 := outside_of_lanes (n := 2621440) q "candidate_vmul" offset fun j => by
      have h : q ≠ "candidate_vmul" ∨ offset ≠ TileShape.linearIndex [2621440] (j,PUnit.unit) := outside.2 (4 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o5 := outside_of_lanes (n := 81920) q "candidate_vmm" offset fun j => by
      have h : q ≠ "candidate_vmm" ∨ offset ≠ TileShape.linearIndex [81920] (j,PUnit.unit) := outside.2 (5 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o6 := outside_of_lanes (n := 81920) q "candidate_vmm_1" offset fun j => by
      have h : q ≠ "candidate_vmm_1" ∨ offset ≠ TileShape.linearIndex [81920] (j,PUnit.unit) := outside.2 (6 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o7 := outside_of_lanes (n := 163840) q "candidate_vcat" offset fun j => by
      have h : q ≠ "candidate_vcat" ∨ offset ≠ TileShape.linearIndex [163840] (j,PUnit.unit) := outside.2 (7 : Fin 8) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M dot1 hdot1 dot2 hdot2 Bool.true seed right q offset o4 o5 o6 o7 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.DeepGemmGroupedForward
