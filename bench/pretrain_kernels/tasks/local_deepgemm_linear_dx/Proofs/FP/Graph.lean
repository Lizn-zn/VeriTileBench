import bench.support.FP.DenseTile

namespace VeriTile.Triton.FP.DeepGemmLinearBackward
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 3000000
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let input0_ptr : RegionName := "input0"
  let out_ptr : RegionName := "out"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vmm_ptr : RegionName := if candidate then "candidate_vmm_1" else "vmm_1"
  triton {
    r0_z = tl.arange($(4194304))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(2048)) % $(2048)) * $(2048)) + (r0_z % $(2048))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(4194304)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
    r1_row = tl.arange($(256))
    r1_col = tl.arange($(2048))
    r1_lane = tl.arange($(2048))
    r1_left = tl.load($(input0_ptr) + ((((((r1_row[:, None] * $(2048)) + r1_lane[None, :]) / $(262144)) % $(2)) * $(262144)) + (((((r1_row[:, None] * $(2048)) + r1_lane[None, :]) / $(2048)) % $(128)) * $(2048)) + (((r1_row[:, None] * $(2048)) + r1_lane[None, :]) % $(2048))), dtype=tl.bfloat16)
    r1_right = tl.load($(vmul_ptr) + (((r1_lane[:, None] % $(2048)) * $(2048)) + (r1_col[None, :] % $(2048))), dtype=tl.bfloat16)
    r1_value = tl.dot(r1_left, r1_right)
    r1_value = r1_value.to(tl.bfloat16)
    tl.store($(vmm_ptr) + ((r1_row[:, None] * $(2048)) + r1_col[None, :]), r1_value)
    z = tl.arange($(524288))
    value = tl.load($(vmm_ptr) + ((((z / $(262144)) % $(2)) * $(262144)) + (((z / $(2048)) % $(128)) * $(2048)) + (z % $(2048))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(524288)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let parameter0_ptr : RegionName := "parameter0"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  triton {
    r0_z = tl.arange($(n))
    r0_value = (tl.load($(parameter0_ptr) + ((((r0_z / $(2048)) % $(2048)) * $(2048)) + (r0_z % $(2048))), dtype=tl.bfloat16) * tl.cast(0.02, tl.bfloat16))
    r0_value = r0_value.to(tl.bfloat16)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vmul_ptr) + r0_z, r0_value)
  }

def stage1 (candidate : Bool) (rows : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vmul_ptr : RegionName := if candidate then "candidate_vmul" else "vmul"
  let vmm_ptr : RegionName := if candidate then "candidate_vmm_1" else "vmm_1"
  triton {
    r1_row = tl.arange($(rows))
    r1_col = tl.arange($(2048))
    r1_lane = tl.arange($(2048))
    r1_left = tl.load($(input0_ptr) + ((((((r1_row[:, None] * $(2048)) + r1_lane[None, :]) / $(262144)) % $(2)) * $(262144)) + (((((r1_row[:, None] * $(2048)) + r1_lane[None, :]) / $(2048)) % $(128)) * $(2048)) + (((r1_row[:, None] * $(2048)) + r1_lane[None, :]) % $(2048))), dtype=tl.bfloat16)
    r1_right = tl.load($(vmul_ptr) + (((r1_lane[:, None] % $(2048)) * $(2048)) + (r1_col[None, :] % $(2048))), dtype=tl.bfloat16)
    r1_value = tl.dot(r1_left, r1_right)
    r1_value = r1_value.to(tl.bfloat16)
    tl.store($(vmm_ptr) + ((r1_row[:, None] * $(2048)) + r1_col[None, :]), r1_value)
  }

def stage2 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vmm_ptr : RegionName := if candidate then "candidate_vmm_1" else "vmm_1"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vmm_ptr) + ((((z / $(262144)) % $(2)) * $(262144)) + (((z / $(2048)) % $(128)) * $(2048)) + (z % $(2048))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

abbrev DotFn (α : Type) (rows : Nat) :=
  Values α .bf16 [rows,2048] → Values α .bf16 [2048,2048] → Values α .fp32 [rows,2048]

def DotSupported {α : Type} (M : Algebra α) (rows : Nat) (dotFn : DotFn α rows) : Prop :=
  ∀ a b, M.dotTyped none .bf16 .bf16 .fp32 {}
    (batch := []) (m := rows) (k := 2048) (n := 2048) a b = some (dotFn a b)

def stage0Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) : {t : State α // run M (stage0 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage0, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def stage1Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (s : State α) : {t : State α // run M (stage1 candidate rows).surfaceBody s = some t} := by
  unfold DotSupported at hdot
  refine ⟨?_, ?_⟩
  swap
  simp [stage1, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs, hdot, DotSupported]
  rfl

def stage2Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) : {t : State α // run M (stage2 candidate n).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage2, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

theorem source_stages (candidate : Bool) :
    (source candidate).surfaceBody = (stage0 candidate 4194304).surfaceBody ++
      ((stage1 candidate 256).surfaceBody ++ (stage2 candidate 524288).surfaceBody) := by rfl

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ n ≤ offset) :
    (stage0Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (s : State α) (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm_1" else "vmm_1") ∨ rows * 2048 ≤ offset) :
    (stage1Execution M candidate rows dotFn hdot s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact DenseTile.matrix_frame rows 2048 _ _ _ q offset outside

theorem stage2_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (s : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage2Execution M candidate n s).val.mem q offset = s.mem q offset := by
  cases candidate
  all_goals
    simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (left right : State α) (same : ∀ offset, left.mem "parameter0" offset = right.mem "parameter0" offset)
    (i : Fin n) :
    (stage0Execution M Bool.false n left).val.mem "vmul" i.val =
      (stage0Execution M Bool.true n right).val.mem "candidate_vmul" i.val := by
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "vmul" _ _ i.val i.isLt, dense_at n "candidate_vmul" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod, same]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat)
    (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (left right : State α) (sameInput : ∀ offset, left.mem "input0" offset = right.mem "input0" offset)
    (sameWeight : ∀ i : Fin 4194304, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val)
    (i : Fin (rows * 2048)) :
    (stage1Execution M Bool.false rows dotFn hdot left).val.mem "vmm_1" i.val =
      (stage1Execution M Bool.true rows dotFn hdot right).val.mem "candidate_vmm_1" i.val := by
  have hx : (fun j : TileIndex [rows,2048] => Cell.read TileDType.bf16 (left.mem "input0"
      ((((j.1.val * 2048 + j.2.1.val) / 262144 % 2) * 262144) +
        (((j.1.val * 2048 + j.2.1.val) / 2048 % 128) * 2048) +
        ((j.1.val * 2048 + j.2.1.val) % 2048)))) =
    (fun j : TileIndex [rows,2048] => Cell.read TileDType.bf16 (right.mem "input0"
      ((((j.1.val * 2048 + j.2.1.val) / 262144 % 2) * 262144) +
        (((j.1.val * 2048 + j.2.1.val) / 2048 % 128) * 2048) +
        ((j.1.val * 2048 + j.2.1.val) % 2048)))) := by
    funext j
    rw [sameInput]
  have hw : (fun j : TileIndex [2048,2048] => Cell.read TileDType.bf16 (left.mem "vmul"
      (j.1.val % 2048 * 2048 + j.2.1.val % 2048))) =
    (fun j : TileIndex [2048,2048] => Cell.read TileDType.bf16 (right.mem "candidate_vmul"
      (j.1.val % 2048 * 2048 + j.2.1.val % 2048))) := by
    funext j
    have bound : j.1.val % 2048 * 2048 + j.2.1.val % 2048 < 4194304 := by omega
    exact congrArg (Cell.read TileDType.bf16) (sameWeight ⟨_,bound⟩)
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [DenseTile.matrix_at_explicit rows 2048 "vmm_1" _ _ i.val i.isLt,
      DenseTile.matrix_at_explicit rows 2048 "candidate_vmm_1" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod]
  rw [hx,hw]

theorem stage2_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 524288)
    (left right : State α)
    (same : ∀ i : Fin 524288, left.mem "vmm_1" i.val = right.mem "candidate_vmm_1" i.val)
    (i : Fin n) :
    (stage2Execution M Bool.false n left).val.mem "out" i.val =
      (stage2Execution M Bool.true n right).val.mem "out" i.val := by
  have normalized : (i.val / 262144 % 2) * 262144 + (i.val / 2048 % 128) * 2048 + i.val % 2048 = i.val := by
    have hi := i.isLt
    omega
  have hi : i.val < 524288 := by have h := i.isLt; omega
  simp only [stage2Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized, same ⟨i.val,hi⟩]

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  h0 : run M (stage0 candidate 4194304).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 256).surfaceBody s0 = some s1
  h2 : run M (stage2 candidate 524288).surfaceBody s1 = some s2

def trace {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 256)
    (hdot : DotSupported M 256 dotFn) (candidate : Bool) (initial : State α) : Trace M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 4194304 initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 256 dotFn hdot s0
  obtain ⟨s2,h2⟩ := stage2Execution M candidate 524288 s1
  exact ⟨s0,s1,s2,h0,h1,h2⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) :
    run M (source candidate).surfaceBody initial = some t.s2 := by
  rw [source_stages, run_append, t.h0]
  simp only [Option.bind_some]
  rw [run_append,t.h1]
  simp only [Option.bind_some]
  exact t.h2

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (a b : State α) (executed : run M (stage0 candidate 4194304).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 4194304 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage0Execution M candidate 4194304 a).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate 4194304 a).property)
  rw [eq]
  exact stage0_frame M candidate 4194304 a q offset outside

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 256) (hdot : DotSupported M 256 dotFn) (candidate : Bool)
    (a b : State α) (executed : run M (stage1 candidate 256).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm_1" else "vmm_1") ∨ 524288 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage1Execution M candidate 256 dotFn hdot a).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate 256 dotFn hdot a).property)
  rw [eq]
  exact stage1_frame M candidate 256 dotFn hdot a q offset outside

theorem stage2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (a b : State α) (executed : run M (stage2 candidate 524288).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ 524288 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage2Execution M candidate 524288 a).val :=
    Option.some.inj (executed.symm.trans (stage2Execution M candidate 524288 a).property)
  rw [eq]
  exact stage2_frame M candidate 524288 a q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true n).surfaceBody right = some rout)
    (sameParameter : ∀ offset, left.mem "parameter0" offset = right.mem "parameter0" offset) (i : Fin n) : lout.mem "vmul" i.val = rout.mem "candidate_vmul" i.val := by
  have el : lout = (stage0Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false n left).property)
  have er : rout = (stage0Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true n right).property)
  rw [el,er]
  exact stage0_same M n left right sameParameter i

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false rows).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true rows).surfaceBody right = some rout)
    (sameInput : ∀ offset, left.mem "input0" offset = right.mem "input0" offset)
    (sameWeight : ∀ i : Fin 4194304, left.mem "vmul" i.val = right.mem "candidate_vmul" i.val) (i : Fin (rows * 2048)) : lout.mem "vmm_1" i.val = rout.mem "candidate_vmm_1" i.val := by
  have el : lout = (stage1Execution M Bool.false rows dotFn hdot left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false rows dotFn hdot left).property)
  have er : rout = (stage1Execution M Bool.true rows dotFn hdot right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true rows dotFn hdot right).property)
  rw [el,er]
  exact stage1_same M rows dotFn hdot left right sameInput sameWeight i

theorem stage2_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 524288)
    (left right lout rout : State α)
    (le : run M (stage2 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage2 Bool.true n).surfaceBody right = some rout)
    (sameDot : ∀ i : Fin 524288, left.mem "vmm_1" i.val = right.mem "candidate_vmm_1" i.val) (i : Fin n) : lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage2Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage2Execution M Bool.false n left).property)
  have er : rout = (stage2Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage2Execution M Bool.true n right).property)
  rw [el,er]
  exact stage2_same M n bounded left right sameDot i

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 256)
    (hdot : DotSupported M 256 dotFn) (initial : State α)
    (left : Trace M Bool.false initial) (right : Trace M Bool.true initial) (i : Fin 524288) :
    left.s2.mem "out" i.val = right.s2.mem "out" i.val := by
  have sameInput : ∀ offset, left.s0.mem "input0" offset = right.s0.mem "input0" offset := by
    intro offset
    rw [stage0_frame_run M Bool.false initial left.s0 left.h0 "input0" offset (Or.inl (by decide)),
        stage0_frame_run M Bool.true initial right.s0 right.h0 "input0" offset (Or.inl (by decide))]
  have sameWeight := stage0_same_run M 4194304 initial initial left.s0 right.s0 left.h0 right.h0 (fun _ => rfl)
  have sameDot := stage1_same_run M 256 dotFn hdot left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 sameInput sameWeight
  exact stage2_same_run M 524288 (by decide) left.s1 right.s1 left.s2 right.s2 left.h2 right.h2 sameDot i

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 256)
    (hdot : DotSupported M 256 dotFn) (candidate : Bool) (initial : State α)
    (t : Trace M candidate initial) (q : RegionName) (offset : Nat)
    (h0 : q ≠ (if candidate then "candidate_vmul" else "vmul") ∨ 4194304 ≤ offset)
    (h1 : q ≠ (if candidate then "candidate_vmm_1" else "vmm_1") ∨ 524288 ≤ offset)
    (h2 : q ≠ "out" ∨ 524288 ≤ offset) : t.s2.mem q offset = initial.mem q offset := by
  rw [stage2_frame_run M candidate t.s1 t.s2 t.h2 q offset h2,
      stage1_frame_run M dotFn hdot candidate t.s0 t.s1 t.h1 q offset h1,
      stage0_frame_run M candidate initial t.s0 t.h0 q offset h0]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (bounds : RegionName → Nat) (hp : 4194304 ≤ bounds "parameter0")
    (hw : n ≤ bounds (if candidate then "candidate_vmul" else "vmul")) (initial : State α) :
    Safety.traceSafeList M bounds (stage0 candidate n).surfaceBody initial := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage0, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hp; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; omega))

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (bounds : RegionName → Nat) (hx : 524288 ≤ bounds "input0")
    (hw : 4194304 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hy : rows * 2048 ≤ bounds (if candidate then "candidate_vmm_1" else "vmm_1")) (initial : State α) :
    Safety.traceSafeList M bounds (stage1 candidate rows).surfaceBody initial := by
  unfold DotSupported at hdot
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage1, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod, hdot]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs, hdot]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | (intro i k; first
        | (refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega))

theorem stage2_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (bounds : RegionName → Nat) (hr : 524288 ≤ bounds (if candidate then "candidate_vmm_1" else "vmm_1"))
    (hy : n ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList M bounds (stage2 candidate n).surfaceBody initial := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage2, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
      Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
      State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
    try simp only [Safety.safeOp.eq_def]
    try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
      evalOp_unfold, State.setReg, numeric, bop, Region.cast, Option.bind,
      Broadcast.leftIndex, Broadcast.rightIndex, integralMod, State.scatter_regs]
    repeat' apply And.intro
    all_goals first
      | exact True.intro
      | (intro i; first
        | (refine Nat.lt_of_lt_of_le ?_ hr; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; omega))

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 256)
    (hdot : DotSupported M 256 dotFn) (candidate : Bool) (bounds : RegionName → Nat)
    (hp : 4194304 ≤ bounds "parameter0") (hx : 524288 ≤ bounds "input0")
    (hw : 4194304 ≤ bounds (if candidate then "candidate_vmul" else "vmul"))
    (hv : 524288 ≤ bounds (if candidate then "candidate_vmm_1" else "vmm_1"))
    (hy : 524288 ≤ bounds "out") (initial : State α) (chain : Trace M candidate initial) :
    Safety.traceSafeList M bounds (source candidate).surfaceBody initial := by
  rw [source_stages, Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 4194304 bounds hp hw initial, ?_⟩
  intro t0 ht0
  have eq0 : t0 = chain.s0 := Option.some.inj (ht0.symm.trans chain.h0)
  subst t0
  rw [Safety.traceSafeList_append]
  refine ⟨stage1_safe M candidate 256 dotFn hdot bounds hx hw hv chain.s0, ?_⟩
  intro t1 ht1
  have eq1 : t1 = chain.s1 := Option.some.inj (ht1.symm.trans chain.h1)
  subst t1
  exact stage2_safe M candidate 524288 bounds hv hy chain.s1

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[4194304],"parameter0"⟩,⟨.bf16,[524288],"input0"⟩]
  outputs := [⟨.bf16,[524288],"out"⟩]
  scratch := [⟨.bf16,[4194304],"vmul"⟩,⟨.bf16,[524288],"vmm_1"⟩,
    ⟨.bf16,[4194304],"candidate_vmul"⟩,⟨.bf16,[524288],"candidate_vmm_1"⟩]
  buffers := ["parameter0","input0","out","vmul","vmm_1","candidate_vmul","candidate_vmm_1"]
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
/-- Exact safe successful typed IO equivalence with the source's typed dot
primitive implemented. The dot input order, dtype/options and all casts remain. -/
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 256)
    (hdot : DotSupported M 256 dotFn) (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) := by
  intro vals _ bounds bounded initial _
  change (io α).InBounds bounds vals at bounded
  have hp : 4194304 ≤ bounds "parameter0" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [4194304] (j,PUnit.unit) < bounds "parameter0" := bounded.2.1 (0 : Fin 2) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hx : 524288 ≤ bounds "input0" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [524288] (j,PUnit.unit) < bounds "input0" := bounded.2.1 (1 : Fin 2) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 524288 ≤ bounds "out" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [524288] (j,PUnit.unit) < bounds "out" := bounded.2.2.1 (0 : Fin 1) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hw : 4194304 ≤ bounds "vmul" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [4194304] (j,PUnit.unit) < bounds "vmul" := bounded.2.2.2 (0 : Fin 4) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hv : 524288 ≤ bounds "vmm_1" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [524288] (j,PUnit.unit) < bounds "vmm_1" := bounded.2.2.2 (1 : Fin 4) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hcw : 4194304 ≤ bounds "candidate_vmul" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [4194304] (j,PUnit.unit) < bounds "candidate_vmul" := bounded.2.2.2 (2 : Fin 4) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hcv : 524288 ≤ bounds "candidate_vmm_1" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [524288] (j,PUnit.unit) < bounds "candidate_vmm_1" := bounded.2.2.2 (3 : Fin 4) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := source Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (Trace M Bool.false seed) := ⟨trace M dotFn hdot Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty (Trace M Bool.true seed) := ⟨trace M dotFn hdot Bool.true seed⟩
  refine ⟨?_, ?_, left.s2, right.s2, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M dotFn hdot Bool.false bounds hp hx hw hv hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M dotFn hdot Bool.true bounds hp hx hcw hcv hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s2.mem "out" (TileShape.linearIndex [524288] j)) =
      mapCell id (right.s2.mem "out" (TileShape.linearIndex [524288] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (trace_same_output M dotFn hdot seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 524288) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [524288] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o0 := outside_of_lanes (n := 4194304) q "vmul" offset fun j => by
      have h : q ≠ "vmul" ∨ offset ≠ TileShape.linearIndex [4194304] (j,PUnit.unit) := outside.2 (0 : Fin 4) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o1 := outside_of_lanes (n := 524288) q "vmm_1" offset fun j => by
      have h : q ≠ "vmm_1" ∨ offset ≠ TileShape.linearIndex [524288] (j,PUnit.unit) := outside.2 (1 : Fin 4) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M dotFn hdot Bool.false seed left q offset o0 o1 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 524288) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [524288] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o2 := outside_of_lanes (n := 4194304) q "candidate_vmul" offset fun j => by
      have h : q ≠ "candidate_vmul" ∨ offset ≠ TileShape.linearIndex [4194304] (j,PUnit.unit) := outside.2 (2 : Fin 4) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have o3 := outside_of_lanes (n := 524288) q "candidate_vmm_1" offset fun j => by
      have h : q ≠ "candidate_vmm_1" ∨ offset ≠ TileShape.linearIndex [524288] (j,PUnit.unit) := outside.2 (3 : Fin 4) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M dotFn hdot Bool.true seed right q offset o2 o3 oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.DeepGemmLinearBackward
