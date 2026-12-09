import bench.support.FP.Lemmas.RMSDivision.ExtExecution
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSDivision.Source
import bench.bug_detection.tasks.ben_rms_div_vs_rsqrt.FPEquiv
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.RMSDivision.Rounded
set_option autoImplicit false
/-! `ben_rms_div_vs_rsqrt` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Row 0 of `x` is `104` in lane 0 and zero elsewhere; every weight is
`w = 11909625 · 2^-29`. The variance is `V = 104²/2048 + 10^-6`.

The original multiplies by `rsqrt V`, which rounds to `A = 14600963 · 2^-25`;
the candidate divides by `sqrt V`, which rounds to `B = 9638919 · 2^-22`.
Then `w · 104 · A` lies just above the bf16 midpoint `257/256` and rounds to
`129/128`, while `w · 104 / B` lies just below it and rounds to `1`. -/
namespace VeriTile.Bench.BugDetection.ben_rms_div_vs_rsqrt.Rounded
open VeriTile.Bench.Lemmas.RMSDivision VeriTile.Bench.Lemmas.RMSDivision.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.RMSDivision.RoundedExec
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput)
open VeriTile.Bench.Lemmas.RMSDivision.SourceGraph (source)
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (roundP_at)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-! ### Scalar rounding facts -/

/-! ### The witness numbers -/

/-! ### The witness -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun j => Ext.fin (xWord j.1.val)
  · exact fun _ => Ext.fin W

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem bound (q : RegionName) (h : q ∈ (IO.FP.io Ext).buffers) : bounds q = 32768 := by
  simp [bounds, h]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*2048] at j
      change TileShape.linearIndex [16*2048] j < bounds "x"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "x" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [2048] at j
      change TileShape.linearIndex [2048] j < bounds "weight"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "weight" (by simp [IO.FP.io, IO.core])]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [16*2048] at j
    change TileShape.linearIndex [16*2048] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "out" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro s
    exact Fin.elim0 s

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨_, rfl, by unfold xWord; split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by norm_num [standardBound, W]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [16*2048] at j
    change start.mem "x" (TileShape.linearIndex [16*2048] j) = Cell.mk .bf16 (Ext.fin (xWord j.1.val))
    rw [show TileShape.linearIndex [16*2048] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · rfl

/-! ### Output cell 0 -/

theorem result_value (candidate : Bool) :
    result back candidate 16 2048 start ((⟨0, by decide⟩ : Fin 16), (⟨0, by decide⟩ : Fin 2048), PUnit.unit) =
      Ext.fin (if candidate then 1 else 129 / 128) := by
  have x0 := widened ((⟨0, by decide⟩ : Fin 16), (⟨0, by decide⟩ : Fin 2048), PUnit.unit)
  simp only [and_self, ↓reduceIte] at x0
  simp only [result, normalized]
  rw [squares, back_literal, back_div _ _ (by norm_num), back_literal, back_add, x0, weight_value]
  cases candidate
  · simp only [Bool.false_eq_true, ↓reduceIte]
    rw [back_rsqrt, if_neg (not_lt.mpr V_pos.le), if_neg V_pos.ne', rsqrt_value, back_mul, back_mul, back_store,
      original_round]
  · simp only [↓reduceIte]
    rw [back_sqrt, if_neg (not_lt.mpr V_pos.le), sqrt_value, back_div _ _ (by norm_num), back_mul, back_store,
      candidate_round]

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 16 2048 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 16 2048 := by rfl

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin (129 / 128)))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem cell (candidate : Bool) :
    (execution back candidate 16 2048 start).val.mem "out" 0 =
      Cell.mk .bf16 (Ext.fin (if candidate then 1 else 129 / 128)) := by
  rw [output_zero back candidate 16 2048 start (by decide) (by decide), result_value]

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start,
    (execution back Bool.false 16 2048 start).val, (execution back Bool.true 16 2048 start).val,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne _ _ (cell Bool.false) (cell Bool.true)⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
    rw [original_source]
    exact safe back Bool.false 16 2048 bounds (by rw [bound "x" (by simp [IO.FP.io, IO.core])])
      (by rw [bound "weight" (by simp [IO.FP.io, IO.core])]; norm_num)
      (by rw [bound "out" (by simp [IO.FP.io, IO.core])]) start
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
    rw [candidate_source]
    exact safe back Bool.true 16 2048 bounds (by rw [bound "x" (by simp [IO.FP.io, IO.core])])
      (by rw [bound "weight" (by simp [IO.FP.io, IO.core])]; norm_num)
      (by rw [bound "out" (by simp [IO.FP.io, IO.core])]) start
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody start = some _
    rw [original_source]
    exact (execution back Bool.false 16 2048 start).property
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody start = some _
    rw [candidate_source]
    exact (execution back Bool.true 16 2048 start).property

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_rms_div_vs_rsqrt.Rounded

