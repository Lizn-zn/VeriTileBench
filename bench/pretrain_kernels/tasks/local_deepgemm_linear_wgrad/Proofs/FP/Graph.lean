import bench.support.FP.DenseTile
namespace VeriTile.Triton.FP.DeepGemmLinearWeightGradient
open Structural PointwiseScratch DenseRoundtrip
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 3000000
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let input1_ptr : RegionName := "input1"
  let out_ptr : RegionName := "out"
  let vmm_1_ptr : RegionName := if candidate then "candidate_vmm_2" else "vmm_1"
  triton {
    r0_row = tl.arange($(2048))
    r0_col = tl.arange($(2048))
    r0_lane = tl.arange($(256))
    r0_left = tl.load($(input1_ptr) + ((((((r0_lane[None, :] * $(2048)) + r0_row[:, None]) / $(262144)) % $(2)) * $(262144)) + (((((r0_lane[None, :] * $(2048)) + r0_row[:, None]) / $(2048)) % $(128)) * $(2048)) + (((r0_lane[None, :] * $(2048)) + r0_row[:, None]) % $(2048))), dtype=tl.bfloat16)
    r0_right = tl.load($(input0_ptr) + ((((((r0_lane[:, None] * $(2048)) + r0_col[None, :]) / $(262144)) % $(2)) * $(262144)) + (((((r0_lane[:, None] * $(2048)) + r0_col[None, :]) / $(2048)) % $(128)) * $(2048)) + (((r0_lane[:, None] * $(2048)) + r0_col[None, :]) % $(2048))), dtype=tl.bfloat16)
    r0_value = tl.dot(r0_left, r0_right)
    r0_value = r0_value.to(tl.bfloat16)
    tl.store($(vmm_1_ptr) + ((r0_row[:, None] * $(2048)) + r0_col[None, :]), r0_value)
    z = tl.arange($(4194304))
    value = tl.load($(vmm_1_ptr) + ((((z / $(2048)) % $(2048)) * $(2048)) + (z % $(2048))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(4194304)])
    tl.store($(out_ptr) + z, value)
  }

def stage0 (candidate : Bool) (rows : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let input1_ptr : RegionName := "input1"
  let vmm_1_ptr : RegionName := if candidate then "candidate_vmm_2" else "vmm_1"
  triton {
    r0_row = tl.arange($(rows))
    r0_col = tl.arange($(2048))
    r0_lane = tl.arange($(256))
    r0_left = tl.load($(input1_ptr) + ((((((r0_lane[None, :] * $(2048)) + r0_row[:, None]) / $(262144)) % $(2)) * $(262144)) + (((((r0_lane[None, :] * $(2048)) + r0_row[:, None]) / $(2048)) % $(128)) * $(2048)) + (((r0_lane[None, :] * $(2048)) + r0_row[:, None]) % $(2048))), dtype=tl.bfloat16)
    r0_right = tl.load($(input0_ptr) + ((((((r0_lane[:, None] * $(2048)) + r0_col[None, :]) / $(262144)) % $(2)) * $(262144)) + (((((r0_lane[:, None] * $(2048)) + r0_col[None, :]) / $(2048)) % $(128)) * $(2048)) + (((r0_lane[:, None] * $(2048)) + r0_col[None, :]) % $(2048))), dtype=tl.bfloat16)
    r0_value = tl.dot(r0_left, r0_right)
    r0_value = r0_value.to(tl.bfloat16)
    tl.store($(vmm_1_ptr) + ((r0_row[:, None] * $(2048)) + r0_col[None, :]), r0_value)
  }

def stage1 (candidate : Bool) (n : Nat) : ComputeKernel :=
  let out_ptr : RegionName := "out"
  let vmm_1_ptr : RegionName := if candidate then "candidate_vmm_2" else "vmm_1"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vmm_1_ptr) + ((((z / $(2048)) % $(2048)) * $(2048)) + (z % $(2048))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

abbrev DotFn (α : Type) (rows : Nat) :=
  Values α .bf16 [rows,256] → Values α .bf16 [256,2048] → Values α .fp32 [rows,2048]

def DotSupported {α : Type} (M : Algebra α) (rows : Nat) (dotFn : DotFn α rows) : Prop :=
  ∀ a b, M.dotTyped none .bf16 .bf16 .fp32 {}
    (batch := []) (m := rows) (k := 256) (n := 2048) a b = some (dotFn a b)

def stage0Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (initial : State α) : {t : State α // run M (stage0 candidate rows).surfaceBody initial = some t} := by
  unfold DotSupported at hdot
  refine ⟨?_, ?_⟩
  swap
  simp [stage0, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs, hdot]
  rfl

def stage1Execution {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (initial : State α) : {t : State α // run M (stage1 candidate n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [stage1, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

theorem source_stages (candidate : Bool) :
    (source candidate).surfaceBody = (stage0 candidate 2048).surfaceBody ++
      (stage1 candidate 4194304).surfaceBody := by rfl

theorem stage0_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (initial : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ (if candidate then "candidate_vmm_2" else "vmm_1") ∨ rows * 2048 ≤ offset) :
    (stage0Execution M candidate rows dotFn hdot initial).val.mem q offset = initial.mem q offset := by
  cases candidate
  all_goals
    simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte] at outside ⊢
    exact DenseTile.matrix_frame rows 2048 _ _ _ q offset outside

theorem stage1_frame {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (n : Nat) (initial : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n ≤ offset) :
    (stage1Execution M candidate n initial).val.mem q offset = initial.mem q offset := by
  simp only [stage1Execution]
  exact dense_frame n _ _ _ q offset outside

theorem stage0_same {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat)
    (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (left right : State α)
    (same0 : ∀ offset, left.mem "input0" offset = right.mem "input0" offset)
    (same1 : ∀ offset, left.mem "input1" offset = right.mem "input1" offset)
    (i : Fin (rows * 2048)) :
    (stage0Execution M Bool.false rows dotFn hdot left).val.mem "vmm_1" i.val =
      (stage0Execution M Bool.true rows dotFn hdot right).val.mem "candidate_vmm_2" i.val := by
  have hx : (fun j : TileIndex [rows,256] => Cell.read TileDType.bf16 (left.mem "input1" (((((((j.2.1.val * 2048) + j.1.val) / 262144) % 2) * 262144) + (((((j.2.1.val * 2048) + j.1.val) / 2048) % 128) * 2048) + (((j.2.1.val * 2048) + j.1.val) % 2048))))) =
    (fun j : TileIndex [rows,256] => Cell.read TileDType.bf16 (right.mem "input1" (((((((j.2.1.val * 2048) + j.1.val) / 262144) % 2) * 262144) + (((((j.2.1.val * 2048) + j.1.val) / 2048) % 128) * 2048) + (((j.2.1.val * 2048) + j.1.val) % 2048))))) := by
    funext j
    rw [same1]
  have hw : (fun j : TileIndex [256,2048] => Cell.read TileDType.bf16 (left.mem "input0" (((((((j.1.val * 2048) + j.2.1.val) / 262144) % 2) * 262144) + (((((j.1.val * 2048) + j.2.1.val) / 2048) % 128) * 2048) + (((j.1.val * 2048) + j.2.1.val) % 2048))))) =
    (fun j : TileIndex [256,2048] => Cell.read TileDType.bf16 (right.mem "input0" (((((((j.1.val * 2048) + j.2.1.val) / 262144) % 2) * 262144) + (((((j.1.val * 2048) + j.2.1.val) / 2048) % 128) * 2048) + (((j.1.val * 2048) + j.2.1.val) % 2048))))) := by
    funext j
    rw [same0]
  simp only [stage0Execution, Bool.false_eq_true, ↓reduceIte]
  rw [DenseTile.matrix_at_explicit rows 2048 "vmm_1" _ _ i.val i.isLt,
      DenseTile.matrix_at_explicit rows 2048 "candidate_vmm_2" _ _ i.val i.isLt]
  simp only [ofFloat, toFloat, integralMod]
  rw [hx,hw]

theorem stage1_same {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 4194304)
    (left right : State α)
    (same : ∀ i : Fin 4194304, left.mem "vmm_1" i.val = right.mem "candidate_vmm_2" i.val)
    (i : Fin n) :
    (stage1Execution M Bool.false n left).val.mem "out" i.val =
      (stage1Execution M Bool.true n right).val.mem "out" i.val := by
  have normalized : (i.val / 2048 % 2048) * 2048 + i.val % 2048 = i.val := by
    have hi := i.isLt
    omega
  have hi : i.val < 4194304 := by have h := i.isLt; omega
  simp only [stage1Execution, Bool.false_eq_true, ↓reduceIte]
  rw [dense_at n "out" _ _ i.val i.isLt, dense_at n "out" _ _ i.val i.isLt]
  simpa only [ofFloat, toFloat, integralMod, normalized, same ⟨i.val,hi⟩]

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (initial : State α) where
  s0 : State α
  s1 : State α
  h0 : run M (stage0 candidate 2048).surfaceBody initial = some s0
  h1 : run M (stage1 candidate 4194304).surfaceBody s0 = some s1

def trace {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 2048)
    (hdot : DotSupported M 2048 dotFn) (candidate : Bool) (initial : State α) : Trace M candidate initial := by
  obtain ⟨s0,h0⟩ := stage0Execution M candidate 2048 dotFn hdot initial
  obtain ⟨s1,h1⟩ := stage1Execution M candidate 4194304 s0
  exact ⟨s0,s1,h0,h1⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool)
    (initial : State α) (t : Trace M candidate initial) :
    run M (source candidate).surfaceBody initial = some t.s1 := by
  rw [source_stages,run_append,t.h0]
  simp only [Option.bind_some]
  exact t.h1

theorem stage0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (candidate : Bool) (a b : State α) (executed : run M (stage0 candidate rows).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ (if candidate then "candidate_vmm_2" else "vmm_1") ∨ rows * 2048 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage0Execution M candidate rows dotFn hdot a).val :=
    Option.some.inj (executed.symm.trans (stage0Execution M candidate rows dotFn hdot a).property)
  rw [eq]
  exact stage0_frame M candidate rows dotFn hdot a q offset outside

theorem stage0_same_run {α : Type} [Inhabited α] (M : Algebra α) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (left right lout rout : State α)
    (le : run M (stage0 Bool.false rows).surfaceBody left = some lout)
    (re : run M (stage0 Bool.true rows).surfaceBody right = some rout)
    (same0 : ∀ offset, left.mem "input0" offset = right.mem "input0" offset)
    (same1 : ∀ offset, left.mem "input1" offset = right.mem "input1" offset) (i : Fin (rows * 2048)) :
    lout.mem "vmm_1" i.val = rout.mem "candidate_vmm_2" i.val := by
  have el : lout = (stage0Execution M Bool.false rows dotFn hdot left).val :=
    Option.some.inj (le.symm.trans (stage0Execution M Bool.false rows dotFn hdot left).property)
  have er : rout = (stage0Execution M Bool.true rows dotFn hdot right).val :=
    Option.some.inj (re.symm.trans (stage0Execution M Bool.true rows dotFn hdot right).property)
  rw [el,er]
  exact stage0_same M rows dotFn hdot left right same0 same1 i

theorem stage1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (candidate : Bool) (a b : State α) (executed : run M (stage1 candidate n).surfaceBody a = some b)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (stage1Execution M candidate n a).val :=
    Option.some.inj (executed.symm.trans (stage1Execution M candidate n a).property)
  rw [eq]
  exact stage1_frame M candidate n a q offset outside

theorem stage1_same_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n ≤ 4194304)
    (left right lout rout : State α)
    (le : run M (stage1 Bool.false n).surfaceBody left = some lout)
    (re : run M (stage1 Bool.true n).surfaceBody right = some rout)
    (same : ∀ i : Fin 4194304, left.mem "vmm_1" i.val = right.mem "candidate_vmm_2" i.val) (i : Fin (n)) :
    lout.mem "out" i.val = rout.mem "out" i.val := by
  have el : lout = (stage1Execution M Bool.false n left).val :=
    Option.some.inj (le.symm.trans (stage1Execution M Bool.false n left).property)
  have er : rout = (stage1Execution M Bool.true n right).val :=
    Option.some.inj (re.symm.trans (stage1Execution M Bool.true n right).property)
  rw [el,er]
  exact stage1_same M n bounded left right same i

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 2048)
    (hdot : DotSupported M 2048 dotFn) (initial : State α)
    (left : Trace M Bool.false initial) (right : Trace M Bool.true initial) (i : Fin 4194304) :
    left.s1.mem "out" i.val = right.s1.mem "out" i.val := by
  have sameDot := stage0_same_run M 2048 dotFn hdot initial initial left.s0 right.s0 left.h0 right.h0 (fun _ => rfl) (fun _ => rfl)
  exact stage1_same_run M 4194304 (by decide) left.s0 right.s0 left.s1 right.s1 left.h1 right.h1 sameDot i

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 2048)
    (hdot : DotSupported M 2048 dotFn) (candidate : Bool) (initial : State α)
    (t : Trace M candidate initial) (q : RegionName) (offset : Nat)
    (hv : q ≠ (if candidate then "candidate_vmm_2" else "vmm_1") ∨ 4194304 ≤ offset)
    (hy : q ≠ "out" ∨ 4194304 ≤ offset) : t.s1.mem q offset = initial.mem q offset := by
  rw [stage1_frame_run M 4194304 candidate t.s0 t.s1 t.h1 q offset hy,
      stage0_frame_run M 2048 dotFn hdot candidate initial t.s0 t.h0 q offset hv]

theorem stage0_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (rows : Nat) (dotFn : DotFn α rows) (hdot : DotSupported M rows dotFn)
    (bounds : RegionName → Nat) (hx : 524288 ≤ bounds "input0") (hz : 524288 ≤ bounds "input1")
    (hy : rows * 2048 ≤ bounds (if candidate then "candidate_vmm_2" else "vmm_1")) (initial : State α) :
    Safety.traceSafeList M bounds (stage0 candidate rows).surfaceBody initial := by
  unfold DotSupported at hdot
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage0, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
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
        | (refine Nat.lt_of_lt_of_le ?_ hz; have hi := i.isLt; have hk := k.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega))

theorem stage1_safe {α : Type} [Inhabited α] (M : Algebra α) (candidate : Bool) (n : Nat)
    (bounds : RegionName → Nat) (hv : 4194304 ≤ bounds (if candidate then "candidate_vmm_2" else "vmm_1"))
    (hy : n ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList M bounds (stage1 candidate n).surfaceBody initial := by
  cases candidate
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte] at *
    simp [stage1, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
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
        | (refine Nat.lt_of_lt_of_le ?_ hv; have hi := i.isLt; omega)
        | (refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; omega))

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 2048)
    (hdot : DotSupported M 2048 dotFn) (candidate : Bool) (bounds : RegionName → Nat)
    (hx : 524288 ≤ bounds "input0") (hz : 524288 ≤ bounds "input1")
    (hv : 4194304 ≤ bounds (if candidate then "candidate_vmm_2" else "vmm_1"))
    (hy : 4194304 ≤ bounds "out") (initial : State α) (chain : Trace M candidate initial) :
    Safety.traceSafeList M bounds (source candidate).surfaceBody initial := by
  rw [source_stages,Safety.traceSafeList_append]
  refine ⟨stage0_safe M candidate 2048 dotFn hdot bounds hx hz hv initial, ?_⟩
  intro t0 ht0
  have eq0 : t0 = chain.s0 := Option.some.inj (ht0.symm.trans chain.h0)
  subst t0
  exact stage1_safe M candidate 4194304 bounds hv hy chain.s0

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[524288],"input0"⟩,⟨.bf16,[524288],"input1"⟩]
  outputs := [⟨.bf16,[4194304],"out"⟩]
  scratch := [⟨.bf16,[4194304],"vmm_1"⟩,⟨.bf16,[4194304],"candidate_vmm_2"⟩]
  buffers := ["input0","input1","out","vmm_1","candidate_vmm_2"]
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
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (dotFn : DotFn α 2048)
    (hdot : DotSupported M 2048 dotFn) (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) := by
  intro vals _ bounds bounded initial _
  change (io α).InBounds bounds vals at bounded
  have hx : 524288 ≤ bounds "input0" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [524288] (j,PUnit.unit) < bounds "input0" := bounded.2.1 (0 : Fin 2) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hz : 524288 ≤ bounds "input1" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [524288] (j,PUnit.unit) < bounds "input1" := bounded.2.1 (1 : Fin 2) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 4194304 ≤ bounds "out" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [4194304] (j,PUnit.unit) < bounds "out" := bounded.2.2.1 (0 : Fin 1) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hv : 4194304 ≤ bounds "vmm_1" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [4194304] (j,PUnit.unit) < bounds "vmm_1" := bounded.2.2.2 (0 : Fin 2) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hc : 4194304 ≤ bounds "candidate_vmm_2" := bound_of_lanes fun j => by
    have h : TileShape.linearIndex [4194304] (j,PUnit.unit) < bounds "candidate_vmm_2" := bounded.2.2.2 (1 : Fin 2) (j,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := source Bool.false, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (Trace M Bool.false seed) := ⟨trace M dotFn hdot Bool.false seed⟩
  obtain ⟨right⟩ : Nonempty (Trace M Bool.true seed) := ⟨trace M dotFn hdot Bool.true seed⟩
  refine ⟨?_, ?_, left.s1, right.s1, ?_, ?_, ?_, ?_, ?_⟩
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M dotFn hdot Bool.false bounds hx hz hv hy seed left
  · simp [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact trace_safe M dotFn hdot Bool.true bounds hx hz hc hy seed right
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.false seed left
  · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run, Structural.exec] using
      trace_run M Bool.true seed right
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.s1.mem "out" (TileShape.linearIndex [4194304] j)) =
      mapCell id (right.s1.mem "out" (TileShape.linearIndex [4194304] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (trace_same_output M dotFn hdot seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 4194304) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [4194304] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ov := outside_of_lanes (n := 4194304) q "vmm_1" offset fun j => by
      have h : q ≠ "vmm_1" ∨ offset ≠ TileShape.linearIndex [4194304] (j,PUnit.unit) := outside.2 (0 : Fin 2) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M dotFn hdot Bool.false seed left q offset ov oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 4194304) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [4194304] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ov := outside_of_lanes (n := 4194304) q "candidate_vmm_2" offset fun j => by
      have h : q ≠ "candidate_vmm_2" ∨ offset ≠ TileShape.linearIndex [4194304] (j,PUnit.unit) := outside.2 (1 : Fin 2) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (trace_frame M dotFn hdot Bool.true seed right q offset ov oy).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean source_stages
#axiomsClean trace_same_output
#axiomsClean trace_safe
#axiomsClean trace_frame
#axiomsClean equivalent
end
end VeriTile.Triton.FP.DeepGemmLinearWeightGradient
