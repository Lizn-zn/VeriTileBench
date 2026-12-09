import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.bug_detection.tasks.ben_embedding_onehot.FPEquiv
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded

/-! `ben_embedding_onehot` is inequivalent under the rule table.

The counterexample rounding is exact everywhere except one point: an fp32
tensor-core step whose exact result is `1` returns `1 + 2^-23`. This is within
the `near` bound `2 · 2^-24`, fp32 arithmetic stays exact, and it admits
`MMA-ADD-ZERO`: `0` stays `0`, and `1 + 2^-23` is itself left unchanged.

The embedding table is all ones and `x` is all zeros. The original loads
`weight[argmax x] = 1`. The candidate's one-hot product accumulates along the
fused chain: its accumulator is `0` until the first nonzero product and
`m + 2^-23` (`m ≥ 1`) afterwards, so it never stores `1`. -/
namespace VeriTile.Bench.BugDetection.ben_embedding_onehot.Rounded
open VeriTile.Bench.Lemmas.EmbeddingOneHot
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph (originalSource candidateSource)
noncomputable section
set_option maxRecDepth 5000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def eps : ℝ := 2 ^ (-23 : ℤ)

theorem eps_pos : 0 < eps := zpow_pos (by norm_num) _

theorem eps_lt_one : eps < 1 := by
  simp only [eps]; norm_num

/-- Exact, except that an fp32 tensor-core step with exact result `1` returns `1 + 2^-23`. -/
def oneMma : Rounding where
  grid _ _ := Set.univ
  round k _ d x := if k = some .mma ∧ d = .fp32 ∧ x = 1 then .fin (1 + eps) else .fin x
  into _ _ _ _ _ _ := trivial
  exactOn p d x _ := by simp
  near k p d x y h := by
    by_cases c : k = some .mma ∧ d = .fp32 ∧ x = 1
    · obtain ⟨rfl, rfl, rfl⟩ := c
      simp only [and_self, if_true] at h
      injection h with h
      subst h
      have r : roundoff p .fp32 = 2 ^ (-24 : ℤ) := by
        rcases p with _ | c
        · rfl
        · cases c <;> rfl
      have t : 0 < tiny p .fp32 := zpow_pos (by norm_num) _
      have two : eps = 2 * 2 ^ (-24 : ℤ) := by
        simp only [eps]; norm_num
      rw [show (1 : ℝ) + eps - 1 = eps by ring, abs_of_pos eps_pos, r,
        show slack (some .mma) = 2 from rfl, two]
      norm_num
      linarith
    · simp only [c, if_false] at h
      injection h with h; subst h; simpa using allowance_nonneg k p d x
  finite k p d x _ := by
    by_cases c : k = some .mma ∧ d = .fp32 ∧ x = 1
    · exact ⟨1 + eps, by simp only [c, and_self, if_true]⟩
    · exact ⟨x, by simp only [c, if_false]⟩
  odd p d x := by simp [Ext.neg]
  mono p d x x' y y' h hy hy' := by
    simp only [reduceCtorEq, false_and, if_false] at hy hy'
    injection hy with hy; injection hy' with hy'; subst hy hy'; exact h

theorem one_ne_one_add_eps : (1 : ℝ) + eps ≠ 1 := by linarith [eps_pos]

theorem oneMma_admitsTable : AdmitsTable oneMma :=
  ⟨admits_of_exact_single _ (fun _ => by simp [oneMma]) (fun _ => by simp [oneMma]),
    fmaContract_of_exact_single _ (fun _ => by simp [oneMma]),
    ⟨fun p d x y hy => by
        simp only [oneMma] at hy ⊢
        split_ifs at hy with c
        · injection hy with hy; subst hy
          simp [one_ne_one_add_eps]
        · injection hy with hy; subst hy
          simp only [ite_eq_right_iff]
          intro c'; exact absurd ⟨c'.1, c'.2.1, c'.2.2⟩ c,
      fun p d => by simp [oneMma]⟩⟩

def plans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

abbrev back : Algebra Ext := FP.ScalarReduction.algebra (algebraOf oneMma plans) plans.sums

/-! ### Generic executions over an indexed-maximum and a matrix-product oracle -/

abbrev IdxOracle := (p : Option ComputeDType) → (d : FloatDType) → {shape : TileShape} →
  (ax : Fin shape.length) → Values Ext d.toTileDType shape →
  Values Ext d.toTileDType (TileShape.eraseAxis shape ax) × Values Ext .nat (TileShape.eraseAxis shape ax)

def IdxSupport (M : Algebra Ext) (I : IdxOracle) : Prop :=
  ∀ p d {shape : TileShape} (ax : Fin shape.length) (xs : Values Ext d.toTileDType shape),
    M.indexedMax p d ax xs = some (I p d ax xs)

abbrev DotOracle := (p : Option ComputeDType) → {m k n : Nat} →
  Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .fp32 [m,n]

def DotSupport (M : Algebra Ext) (D : DotOracle) : Prop :=
  ∀ (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]),
    M.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b = some (D p a b)

def originalExecution (M : Algebra Ext) (I : IdxOracle) (hI : IdxSupport M I) (n : Nat) (initial : State Ext) :
    {final : State Ext // run M (originalSource n).surfaceBody initial = some final} := by
  unfold IdxSupport at hI
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hI,TileShape.axisDim]
  rfl

def candidateExecution (M : Algebra Ext) (I : IdxOracle) (hI : IdxSupport M I)
    (D : DotOracle) (hD : DotSupport M D) (n : Nat) (initial : State Ext) :
    {final : State Ext // run M (candidateSource n).surfaceBody initial = some final} := by
  unfold IdxSupport at hI
  unfold DotSupport at hD
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hI,hD,TileShape.axisDim]
  rfl

theorem original_out (M : Algebra Ext) (I : IdxOracle) (hI : IdxSupport M I) (n : Nat) (positive : 0<n)
    (initial : State Ext) : ∃ off, (originalExecution M I hI n initial).val.mem "out" 0 =
      Cell.mk .bf16 (Cell.read .bf16 (initial.mem "weight" off)) := by
  simp only [originalExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ 0 (by omega)]
  simp only [FP.DenseTile.matrixIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  exact ⟨_, rfl⟩

theorem candidate_out (M : Algebra Ext) (I : IdxOracle) (hI : IdxSupport M I) (D : DotOracle) (hD : DotSupport M D)
    (n : Nat) (positive : 0<n) (initial : State Ext) :
    ∃ A : Values Ext .bf16 [n,1024],
      (∀ i, A i = M.cast none .real .bf16 (M.literal (some .fp32) .real 1.0) ∨
        A i = M.cast none .real .bf16 (M.literal (some .fp32) .real 0.0)) ∧
      (candidateExecution M I hI D hD n initial).val.mem "out" 0 = Cell.mk .bf16
        (M.cast none .fp32 .bf16 (D (some .fp32) A (fun i => Cell.read .bf16 (initial.mem "weight" (i.1.val*2048+i.2.1.val)))
          ((⟨0, positive⟩ : Fin n), (⟨0, by decide⟩ : Fin 2048), PUnit.unit))) := by
  refine ⟨?A, ?shape, ?value⟩
  case value =>
    simp only [candidateExecution]
    rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ 0 (by omega)]
    simp only [FP.DenseTile.matrixIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
      Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,integralMod,numericEq,bop,
      Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq,id_eq]
    rfl
  case shape =>
    intro i
    try dsimp only
    split <;> simp

/-! ### The counterexample backend -/

def backIdx : IdxOracle := fun _ dtype {shape} ax xs =>
  (fun i => ofFloat dtype (pickFold Ext.maxNum .nan ((List.finRange (TileShape.axisDim shape ax)).map
      fun k => toFloat dtype (xs (TileShape.insertAxisIndex shape ax i k)))),
   fun i =>
    let lanes := (List.finRange (TileShape.axisDim shape ax)).map fun k =>
      toFloat dtype (xs (TileShape.insertAxisIndex shape ax i k))
    let best := pickFold Ext.maxNum .nan lanes
    (lanes.findIdx? (fun x => x.eq best)).getD 0)

theorem back_idx : IdxSupport back backIdx := fun _ _ _ _ _ => rfl

def backDot : DotOracle := fun p {_ _ _} a b i =>
  ofFloat .fp32 (dotValues oneMma p ⟨id, some .mma, some .mma, .fp32⟩ plans.dots []
    (fun j => toFloat .bf16 (a j)) (fun j => toFloat .bf16 (b j)) none i)

theorem back_dot : DotSupport back backDot := by
  intro p m k n a b
  show (algebraOf oneMma plans).dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b = _
  simp only [algebraOf, dotSpec, format]
  simp
  rfl

theorem idx_bound (n : Nat) (p : Option ComputeDType) (xs : Values Ext FloatDType.real.toTileDType [n,1024])
    (i : TileIndex (TileShape.eraseAxis [n,1024] 1)) :
    (backIdx p .real (shape := [n,1024]) 1 xs).2 i < 1024 := by
  simp only [backIdx]
  generalize hl : (List.finRange (TileShape.axisDim [n,1024] 1)).map _ = lanes
  have len : lanes.length = 1024 := by rw [← hl]; simp; rfl
  cases h : lanes.findIdx? _ with
  | none => simp
  | some n =>
    simp only [Option.getD_some]
    have := (List.findIdx?_eq_some_iff_findIdx_eq.mp h).1
    simpa [len] using this

/-- The accumulator values of the candidate's chain: `0`, or `m + 2^-23` with `m ≥ 1`. -/
def Reach (v : ℝ) : Prop := v = 0 ∨ ∃ m : ℕ, 1 ≤ m ∧ v = m + eps

theorem reach_ne_one {v : ℝ} (h : Reach v) : v ≠ 1 := by
  rcases h with rfl | ⟨m, hm, rfl⟩
  · norm_num
  · have : (1 : ℝ) ≤ m := by exact_mod_cast hm
    linarith [eps_pos]

theorem chain_reach {k : Nat} (x : Fin k → Ext) (hx : ∀ t, x t = .fin 1 ∨ x t = .fin 0)
    (l : List (Fin k)) (v : ℝ) (hv : Reach v) :
    ∃ w, l.foldl (fun acc t => oneMma.apply (some .mma) (some .fp32) .fp32 (acc.add ((x t).mul (.fin 1))))
      (.fin v) = .fin w ∧ Reach w := by
  induction l generalizing v with
  | nil => exact ⟨v, rfl, hv⟩
  | cons t l ih =>
    rw [List.foldl_cons]
    have step : ∃ v', oneMma.apply (some .mma) (some .fp32) .fp32 ((Ext.fin v).add ((x t).mul (.fin 1))) =
        .fin v' ∧ Reach v' := by
      have keep : ∀ u : ℝ, u ≠ 1 → oneMma.apply (some .mma) (some .fp32) .fp32 (.fin u) = .fin u := by
        intro u hu; simp [Rounding.apply, oneMma, hu]
      rcases hx t with h | h <;> rw [h] <;> simp only [Ext.mul, Ext.add, mul_one, mul_zero, add_zero]
      · rcases hv with rfl | ⟨m, hm, rfl⟩
        · refine ⟨1 + eps, ?_, Or.inr ⟨1, le_rfl, by norm_num⟩⟩
          simp [Rounding.apply, oneMma]
        · refine ⟨(m + 1 : ℕ) + eps, ?_, Or.inr ⟨m + 1, by omega, rfl⟩⟩
          have hne : (m : ℝ) + eps + 1 ≠ 1 := by
            have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
            linarith [eps_pos]
          rw [keep _ hne]; push_cast; ring_nf
      · exact ⟨v, keep v (reach_ne_one hv), hv⟩
    obtain ⟨v', hv', rv'⟩ := step
    rw [hv']
    exact ih v' rv'

theorem candidate_value (n : Nat) (positive : 0<n) (A : Values Ext .bf16 [n,1024])
    (hA : ∀ i, A i = back.cast none .real .bf16 (back.literal (some .fp32) .real 1.0) ∨
      A i = back.cast none .real .bf16 (back.literal (some .fp32) .real 0.0)) :
    ∃ w, back.cast none .fp32 .bf16 (backDot (some .fp32) A (fun _ => Ext.fin 1)
      ((⟨0, positive⟩ : Fin n), (⟨0, by decide⟩ : Fin 2048), PUnit.unit)) = .fin w ∧ w ≠ 1 := by
  have one : back.cast none .real .bf16 (back.literal (some .fp32) .real 1.0) = .fin 1 := by
    simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma]; norm_num
  have zero : back.cast none .real .bf16 (back.literal (some .fp32) .real 0.0) = .fin 0 := by
    simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma]; norm_num
  have vals : ∀ t : Fin 1024, A ((⟨0, positive⟩ : Fin n), t, PUnit.unit) = .fin 1 ∨
      A ((⟨0, positive⟩ : Fin n), t, PUnit.unit) = .fin 0 := by
    intro t
    rcases hA ((⟨0, positive⟩ : Fin n), t, PUnit.unit) with h | h
    · exact Or.inl (h.trans one)
    · exact Or.inr (h.trans zero)
  obtain ⟨w, hw, rw'⟩ := chain_reach (fun t => A ((⟨0, positive⟩ : Fin n), t, PUnit.unit)) vals
    (List.finRange 1024) 0 (Or.inl rfl)
  refine ⟨w, ?_, reach_ne_one rw'⟩
  simp only [backDot, dotValues, dotEntry, plans, ofFloat, toFloat, id_eq, Option.map_none,
    Option.getD_none]
  have r0 : oneMma.round none (some .fp32) .fp32 0 = .fin 0 := by simp [oneMma]
  simp only [ite_self, r0, hw]
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma]

/-! ### Safety, for any backend whose indexed maximum stays on the axis -/

theorem original_safe (M : Algebra Ext) (I : IdxOracle) (hI : IdxSupport M I) (n : Nat)
    (hb : ∀ p (xs : Values Ext FloatDType.real.toTileDType [n,1024]) i, (I p .real (shape := [n,1024]) 1 xs).2 i < 1024)
    (bounds : RegionName → Nat) (hx : n*1024 ≤ bounds "x") (hw : 2097152 ≤ bounds "weight")
    (ho : n*2048 ≤ bounds "out") (initial : State Ext) :
    Safety.traceSafeList M bounds (originalSource n).surfaceBody initial := by
  unfold IdxSupport at hI
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod,
    hI,TileShape.axisDim]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,State.scatter_regs]
  refine ⟨?_,?_,?_⟩
  · intro row k
    have hr := row.isLt
    have hk := k.isLt
    have : row.val*1024+k.val < n*1024 := by nlinarith
    exact lt_of_lt_of_le this hx
  · intro row col
    have hc := col.isLt
    have key : ∀ X : Nat, X < 1024 → X*2048 + col.val < bounds "weight" :=
      fun X hX => lt_of_lt_of_le (by omega) hw
    exact key _ (hb _ _ _)
  · intro row col
    have hr := row.isLt
    have hc := col.isLt
    have : row.val*2048+col.val < n*2048 := by nlinarith
    exact lt_of_lt_of_le this ho

theorem candidate_safe (M : Algebra Ext) (I : IdxOracle) (hI : IdxSupport M I) (D : DotOracle) (hD : DotSupport M D)
    (n : Nat) (bounds : RegionName → Nat) (hx : n*1024 ≤ bounds "x") (hw : 2097152 ≤ bounds "weight")
    (ho : n*2048 ≤ bounds "out") (initial : State Ext) :
    Safety.traceSafeList M bounds (candidateSource n).surfaceBody initial := by
  unfold IdxSupport at hI
  unfold DotSupport at hD
  simp [candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod,
    hI,hD,TileShape.axisDim]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,State.scatter_regs]
  refine ⟨?_,?_,?_⟩
  · intro row k
    have hr := row.isLt
    have hk := k.isLt
    have : row.val*1024+k.val < n*1024 := by nlinarith
    exact lt_of_lt_of_le this hx
  · intro k col
    have hk := k.isLt
    have hc := col.isLt
    have : k.val*2048+col.val < 2097152 := by omega
    exact lt_of_lt_of_le this hw
  · intro row col
    have hr := row.isLt
    have hc := col.isLt
    have : row.val*2048+col.val < n*2048 := by nlinarith
    exact lt_of_lt_of_le this ho

/-! ### The witness -/

abbrev interface := IO.FP.io Ext

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original.surfaceBody = (originalSource 64).surfaceBody := rfl
theorem candidate_source : Kernels.candidate.surfaceBody = (candidateSource 64).surfaceBody := rfl

def vals : interface.Inputs :=
  Fin.cases (fun _ => Ext.fin 0) (Fin.cases (fun _ => Ext.fin 1) (fun i => Fin.elim0 i))

def witnessState : State Ext where
  mem := fun r _ => Cell.mk .bf16 (Ext.fin (if r = "weight" then 1 else 0))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def capacity (r : RegionName) : Nat :=
  if r = "x" then 65536 else if r = "weight" then 2097152 else if r = "out" then 131072 else 0

def bounds (r : RegionName) : Nat := if r ∈ interface.buffers then capacity r else 0

theorem bound_x : bounds "x" = 65536 := by decide +kernel
theorem bound_weight : bounds "weight" = 2097152 := by decide +kernel
theorem bound_out : bounds "out" = 131072 := by decide +kernel

private theorem inputFits (port : Fin interface.inputs.length) :
    TileShape.product interface.inputs[port].shape ≤ bounds interface.inputs[port].buf := by
  fin_cases port <;> decide +kernel
private theorem outputFits (port : Fin interface.outputs.length) :
    TileShape.product interface.outputs[port].shape ≤ bounds interface.outputs[port].buf := by
  fin_cases port <;> decide +kernel
private theorem scratchFits (port : Fin interface.scratch.length) :
    TileShape.product interface.scratch[port].shape ≤ bounds interface.scratch[port].buf := by
  exact Fin.elim0 port

theorem bounded : interface.InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds,if_neg outside]
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (inputFits i)
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (outputFits i)
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (scratchFits i)

theorem witness_typed : interface.InputCells vals witnessState := by
  intro port j _
  fin_cases port
  · rfl
  · rfl

alias bounded_zero := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_zero
alias bounded_one := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_one

theorem standard_inputs : StandardInputs interface vals := by
  intro i j _
  fin_cases i
  · exact bounded_zero
  · exact bounded_one

theorem seed_mem (k : ComputeKernel) (r : RegionName) (off : Nat) :
    ((job k oneMma plans).initial witnessState).mem r off =
      Cell.mk .bf16 (Ext.fin (if r = "weight" then 1 else 0)) := by
  rw [Invocation.initial_mem]; rfl

theorem original_cell :
    ∃ a, runSchedule [job Kernels.original oneMma plans] witnessState = some a ∧
      ScheduleSafe bounds [job Kernels.original oneMma plans] witnessState ∧
      a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1) := by
  have outL := original_out back backIdx back_idx 64 (by decide) ((job Kernels.original oneMma plans).initial witnessState)
  have runL := (originalExecution back backIdx back_idx 64 ((job Kernels.original oneMma plans).initial witnessState)).property
  have safeL := original_safe back backIdx back_idx 64 (idx_bound 64) bounds (by rw [bound_x]) (by rw [bound_weight])
    (by rw [bound_out]) ((job Kernels.original oneMma plans).initial witnessState)
  generalize (originalExecution back backIdx back_idx 64 ((job Kernels.original oneMma plans).initial witnessState)).val = a
    at runL outL
  obtain ⟨off, outL⟩ := outL
  refine ⟨a, ?_, ?_, ?_⟩
  · rw [runSchedule_singleton]
    simpa [pair,job,Invocation.run,FP.Structural.exec,original_source] using runL
  · rw [scheduleSafe_singleton]
    simpa [pair,job,Invocation.Safe,TraceSafe,original_source] using safeL
  · rw [outL, seed_mem]; simp

theorem candidate_cell :
    ∃ b, runSchedule [job Kernels.candidate oneMma plans] witnessState = some b ∧
      ScheduleSafe bounds [job Kernels.candidate oneMma plans] witnessState ∧
      ∃ w, w ≠ 1 ∧ b.mem "out" 0 = Cell.mk .bf16 (Ext.fin w) := by
  have outR := candidate_out back backIdx back_idx backDot back_dot 64 (by decide)
    ((job Kernels.candidate oneMma plans).initial witnessState)
  have runR := (candidateExecution back backIdx back_idx backDot back_dot 64
    ((job Kernels.candidate oneMma plans).initial witnessState)).property
  have safeR := candidate_safe back backIdx back_idx backDot back_dot 64 bounds (by rw [bound_x])
    (by rw [bound_weight]) (by rw [bound_out]) ((job Kernels.candidate oneMma plans).initial witnessState)
  generalize (candidateExecution back backIdx back_idx backDot back_dot 64
    ((job Kernels.candidate oneMma plans).initial witnessState)).val = b at runR outR
  obtain ⟨A, hA, outR⟩ := outR
  refine ⟨b, ?_, ?_, ?_⟩
  · rw [runSchedule_singleton]
    simpa [pair,job,Invocation.run,FP.Structural.exec,candidate_source] using runR
  · rw [scheduleSafe_singleton]
    simpa [pair,job,Invocation.Safe,TraceSafe,candidate_source] using safeR
  · have weights : (fun i : TileIndex [1024,2048] => Cell.read .bf16
        (((job Kernels.candidate oneMma plans).initial witnessState).mem "weight" (i.1.val*2048+i.2.1.val))) =
        fun _ => Ext.fin 1 := by
      funext i; rw [seed_mem]; simp
    obtain ⟨w, hw, ne⟩ := candidate_value 64 (by decide) A hA
    exact ⟨w, ne, by rw [outR, weights, hw]⟩

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1)) (w : ℝ) (ne : w ≠ 1)
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin w)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact ne values.symm

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨left, runLeft, safeLeft, cellLeft⟩ := original_cell
  obtain ⟨right, runRight, safeRight, w, ne, cellRight⟩ := candidate_cell
  exact ⟨oneMma, oneMma_admitsTable, plans, vals, trivial, standard_inputs, bounds, witnessState, left, right,
    bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft w ne cellRight⟩

#axiomsClean inequivalent

end
end VeriTile.Bench.BugDetection.ben_embedding_onehot.Rounded
