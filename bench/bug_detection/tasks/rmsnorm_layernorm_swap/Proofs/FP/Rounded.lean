import bench.support.FP.Rounded.Model
import bench.bug_detection.tasks.rmsnorm_layernorm_swap.Proofs.FP.CandidateGeneric
import bench.bug_detection.tasks.rmsnorm_layernorm_swap.IO
import bench.bug_detection.tasks.rmsnorm_layernorm_swap.FPEquiv
import bench.support.FP.Rounded.Exact

/-! `rmsnorm_layernorm_swap` (RMSNorm versus mean-centred LayerNorm) is
inequivalent under the rule table, by a counterexample with no rounding at all. -/
namespace VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false


/-- The task's public pair, read in the rounded-real model. -/
abbrev pair : Pair := original.pair candidate

def plans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

def back : Algebra Ext := FP.ScalarReduction.algebra (algebraOf exact plans) plans.sums

/-! Exact arithmetic on finite values, stated once. -/
theorem back_add (p d) (a b : ℝ) : back.binary p d .add (.fin a) (.fin b) = .fin (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.add]
theorem back_sub (p d) (a b : ℝ) : back.binary p d .sub (.fin a) (.fin b) = .fin (a + -b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.add, Ext.neg]
theorem back_mul (p d) (a b : ℝ) : back.binary p d .mul (.fin a) (.fin b) = .fin (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.mul]
theorem back_div (p d) (a b : ℝ) (h : b ≠ 0) : back.binary p d .div (.fin a) (.fin b) = .fin (a / b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, binaryExact, Ext.div, h]
theorem back_literal (p d) (x : ℝ) : back.literal p d x = .fin x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, exact]
theorem back_cast (p s d) (a : ℝ) : back.cast p s d (.fin a) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact]
theorem back_load (a : ℝ) : back.fp32Load (.fin a) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact]
theorem back_rsqrt (p) (a : ℝ) : back.unary p .rsqrt (.fin a) =
    if a < 0 then .nan else if a = 0 then .posInf else .fin (1 / Real.sqrt a) := by
  simp only [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, exact, unaryFin]
  split_ifs <;> rfl

/-! ### Sums in exact arithmetic -/

alias add_fin := VeriTile.Bench.RoundedExt.Exact.add_fin

alias zero_fin := VeriTile.Bench.RoundedExt.Exact.zero_fin

theorem tree_value {n : Nat} (xs : Fin n → Ext) (f : Fin n → ℝ) (h : ∀ i, xs i = .fin (f i))
    (t : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf exact plans) xs
        (FP.ScalarArithmetic.zero (algebraOf exact plans)) t =
      .fin ((t.leaves.map fun o => o.elim 0 f).sum) := by
  induction t with
  | input i => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, h]
  | zero => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, zero_fin]
  | add a b iha ihb =>
      simp only [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, iha, ihb, add_fin,
        List.map_append, List.sum_append]

theorem plan_sum_const {n : Nat} (c : ℝ) (p : FP.Equational.ReductionPlan n) :
    (p.tree.leaves.map fun o => o.elim 0 (fun _ : Fin n => c)).sum = n * c := by
  rw [(p.valid.map _).sum_eq]
  simp [List.map_append, List.sum_append, Function.comp_def]

theorem rowSum_const (rows width : Nat) (c : ℝ) (i) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true (fun _ => Ext.fin c) i =
      .fin (width * c) := by
  show FP.ScalarReduction.value (algebraOf exact plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.true (fun _ => Ext.fin c) i)
    (fun _ => c) (fun _ => rfl) _).trans ?_
  rw [plan_sum_const]
  rfl

/-! ### The witness: every input element and every weight equal to one -/

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun _ => Ext.fin 1
  · exact fun _ => Ext.fin 1

def start : State Ext where
  mem := fun q _ =>
    if q = "x" then Cell.mk .bf16 (Ext.fin 1)
    else if q = "weight" then Cell.mk .real (Ext.fin 1)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem x_bound : bounds "x" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem w_bound : bounds "weight" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem y_bound : bounds "out" = 32768 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "x"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound] using j.1.isLt
    · change TileIndex [2048] at j
      change TileShape.linearIndex [2048] j < bounds "weight"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,y_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i <;> exact ⟨1, rfl, by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i <;> rfl

/-! ### Both sources on the witness, in exact arithmetic -/

theorem read_x (n : Nat) : (start.mem "x" n).read .bf16 = Ext.fin 1 := by
  simp [start, Cell.read]

theorem read_w (n : Nat) : (start.mem "weight" n).read .real = Ext.fin 1 := by
  simp [start, Cell.read]

open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph in
theorem widened (rows width : Nat) :
    Generic.widenedInput back rows width start = fun _ => Ext.fin 1 := by
  funext i
  simp only [Generic.widenedInput, read_x, back_cast]

open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph in
/-- RMSNorm on the all-ones input: a nonzero value. -/
theorem original_value (i : TileIndex [16,2048]) :
    Generic.result back Bool.false 16 2048 2048.0 start i =
      Ext.fin (1 * (1 * (1 / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001)))) := by
  have nz : (2048.0 : ℝ) ≠ 0 := by norm_num
  have h1 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 < 0) := by norm_num
  have h2 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 = 0) := by norm_num
  simp only [Generic.result, Generic.scale, Generic.normalized, Generic.sumSquares, widened,
    back_mul, rowSum_const, back_literal, back_div _ _ _ _ nz, back_add, back_rsqrt, read_w,
    back_load, back_cast, Bool.false_eq_true, if_false, Nat.cast_ofNat, h1, h2]

theorem centered_zero : VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.centered back 16 2048 2048 start = fun _ => Ext.fin 0 := by
  have nz : ((2048 : Nat) : ℝ) ≠ 0 := by norm_num
  funext i
  simp only [VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.centered, widened, rowSum_const, back_literal, back_div _ _ _ _ nz, back_sub]
  norm_num

theorem squares_zero : VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.squareLanes back 16 2048 2048 start = fun _ => Ext.fin 0 := by
  funext i
  simp only [VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.squareLanes, centered_zero, back_mul]
  norm_num

/-- Mean-centred LayerNorm on the all-ones input: exactly zero. -/
theorem candidate_value (i : TileIndex [16,2048]) :
    VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.result back 16 2048 2048 start i = Ext.fin 0 := by
  have nz : (2048.0 : ℝ) ≠ 0 := by norm_num
  simp only [VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.result, VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.centeredSum, squares_zero, centered_zero, rowSum_const, back_literal,
    back_div _ _ _ _ nz, back_mul, back_add, back_rsqrt, read_w, back_load, back_cast]
  norm_num
  simp only [back_mul, back_cast]
  norm_num

/-! ### Assembly -/

theorem original_source : Kernels.original = VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.source Bool.false 16 2048 2048.0 := by rfl
theorem candidate_source : Kernels.candidate = VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.candidateSource 16 2048 2048 := by rfl

def left : State Ext := (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.execution back Bool.false 16 2048 2048.0 start).val
def right : State Ext := (VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.execution back 16 2048 2048 start).val

theorem left_cell : left.mem "out" 0 =
    Cell.mk .bf16 (Ext.fin (1 * (1 * (1 / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001))))) := by
  have h := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.output_cell back Bool.false 16 2048 2048.0 start
    (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.offset, Nat.zero_mul, Nat.zero_add, original_value] at h
  unfold left
  exact h

theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0) := by
  have h := VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.output_cell back 16 2048 2048 start (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.offset, Nat.zero_mul, Nat.zero_add, candidate_value] at h
  unfold right
  exact h

theorem value_ne : (1 * (1 * (1 / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001))) : ℝ) ≠ 0 := by
  have pos : (0 : ℝ) < 2048 * (1 * 1) / 2048.0 + 0.000001 := by norm_num
  have := Real.sqrt_pos.mpr pos
  positivity

theorem cell_ne :
    mapCell id (Cell.mk .bf16 (Ext.fin (1 * (1 * (1 / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001)))))) ≠
      mapCell (α := Ext) id (Cell.mk .bf16 (Ext.fin 0)) := by
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  exact value_ne (by injection values)

theorem safe_left : ScheduleSafe bounds [job Kernels.original exact plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.safe back Bool.false 16 2048 2048.0 bounds
    (by rw [x_bound]) (by rw [w_bound]; decide) (by rw [y_bound]) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate exact plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.safe back 16 2048 2048 bounds
    (by rw [x_bound]) (by rw [w_bound]; decide) (by rw [y_bound]) start

theorem run_left : runSchedule [job Kernels.original exact plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.execution back Bool.false 16 2048 2048.0 start).property

theorem run_right : runSchedule [job Kernels.candidate exact plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic.execution back 16 2048 2048 start).property

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin (1 * (1 * (1 / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001))))))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  exact cell_ne

/-- Headline: RMSNorm and mean-centred LayerNorm are inequivalent under the
rule table. The counterexample uses no rounding at all. -/
theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨exact, exact_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right left_cell right_cell⟩

#print axioms inequivalent

/-- Consequently the pair is not equivalent under the rule table. -/
theorem not_equivalent : ¬ pair.Equivalent := pair.exclusive inequivalent

#print axioms not_equivalent
end
end VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.Rounded
