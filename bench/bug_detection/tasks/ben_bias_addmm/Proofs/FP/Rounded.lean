import bench.support.FP.Rounded.Single
import bench.support.FP.Lemmas.BiasAddmm.Stages
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.bug_detection.tasks.ben_bias_addmm.IO
import bench.bug_detection.tasks.ben_bias_addmm.Kernels
import bench.bug_detection.tasks.ben_bias_addmm.FPEquiv
import bench.support.FP.Lemmas.BiasAddmm.Rounded
set_option autoImplicit false
/-! `ben_bias_addmm` is inequivalent under the rule table. The counterexample
keeps fp32 arithmetic exact and rounds everything else to nearest. Every `x`
is `65/64`, every weight `9/8` and every bias `-2336`; all three are bf16
values. Each output's matrix product is `2048 · 585/512 = 2340`. The original
rounds it to bf16 first (`2336`) and then adds the bias, storing `0`. The
candidate accumulates the products onto the bias and rounds once, storing `4`. -/
namespace VeriTile.Bench.BugDetection.ben_bias_addmm.Rounded
open VeriTile.Bench.Lemmas.BiasAddmm VeriTile.Bench.Lemmas.BiasAddmm.Rounded
open VeriTile Triton FP.Structural FP.DenseRoundtrip FP.PointwiseScratch
open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph (originalSource candidateSource)
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

/-! ### Matrix products on this backend -/

/-! ### Execution -/

/-! ### Matrix-product entries as accumulation chains -/

/-! ### The witness -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun _ => Ext.fin A
  · exact fun _ => Ext.fin B
  · exact fun _ => Ext.fin C

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 4194304 else 0

theorem x_bound : bounds "x" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem w_bound : bounds "weight" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem b_bound : bounds "bias" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem y_bound : bounds "out" = 4194304 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*2048] at j
      change TileShape.linearIndex [16*2048] j < bounds "x"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
    · change TileIndex [2048*2048] at j
      change TileShape.linearIndex [2048*2048] j < bounds "weight"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound] using j.1.isLt
    · change TileIndex [2048] at j
      change TileShape.linearIndex [2048] j < bounds "bias"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,b_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [16*2048] at j
    change TileShape.linearIndex [16*2048] j < bounds "out"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,y_bound]
    exact Nat.lt_trans j.1.isLt (by decide)
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨A, rfl, by norm_num [standardBound, A]⟩
  · exact ⟨B, rfl, by norm_num [standardBound, B]⟩
  · exact ⟨C, rfl, by norm_num [standardBound, C, abs_of_neg]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i <;> rfl

/-! ### Real facts -/

/-! ### The two stored values -/

/-! ### Assembly -/

theorem original_safe (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hw : 4194304≤bounds "weight")
    (hb : 2048≤bounds "bias") (ho : 32768≤bounds "out") (initial : State Ext) :
    Safety.traceSafeList back bounds (originalSource 16 2048 2048).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported,acc_supported]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    change i.val*2048+j.val < bounds "x"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change j.val*2048+i.val < bounds "weight"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i
    change i.val < bounds "bias"
    have hi := i.isLt
    omega
  · intro i j
    change i.val*2048+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega

theorem candidate_safe (bounds : RegionName → Nat)
    (hx : 32768≤bounds "x") (hw : 4194304≤bounds "weight")
    (hb : 2048≤bounds "bias") (ho : 32768≤bounds "out") (initial : State Ext) :
    Safety.traceSafeList back bounds (candidateSource 16 2048 2048).surfaceBody initial := by
  simp [candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported,acc_supported]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    change i.val*2048+j.val < bounds "x"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change j.val*2048+i.val < bounds "weight"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i
    change i.val < bounds "bias"
    have hi := i.isLt
    omega
  · intro i j
    change i.val*2048+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega

theorem original_source : Kernels.original = originalSource 16 2048 2048 := by rfl
theorem candidate_source : Kernels.candidate = candidateSource 16 2048 2048 := by rfl

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact original_safe bounds (by rw [x_bound]; decide) (by rw [w_bound]) (by rw [b_bound]; decide)
    (by rw [y_bound]; decide) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact candidate_safe bounds (by rw [x_bound]; decide) (by rw [w_bound]) (by rw [b_bound]; decide)
    (by rw [y_bound]; decide) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (originalExecution 16 2048 2048 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (candidateExecution 16 2048 2048 start).property

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin 4)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right left_cell right_cell⟩

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_bias_addmm.Rounded

