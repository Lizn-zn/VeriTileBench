import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtCandidateRun
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalRun
import bench.bug_detection.tasks.ben_online_softmax.FPEquiv

/-! `ben_online_softmax` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Queries and keys are zero, and in every head the value at key 0 is
`65/128` in every lane; all other values are zero.

Query row 2 sees keys 0, 1 and 2 with equal scores, so each weighs `1/3`.

* The original materialises the probabilities in bf16: `1/3` becomes
  `171/512`, and the product with the values gives `171/512 · 65/128`, stored
  as `87/512`.
* The candidate keeps the running numerator `65/128` and sum `3` in fp32 and
  divides at the end: `65/384`, stored as `173/1024`. -/
namespace VeriTile.Bench.BugDetection.ben_online_softmax.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.OnlineSoftmax.Rounded (SampleMemory valueWord aV run_original run_candidate
  originalSource candidateSource original_source candidate_source onlineWord materializedCell)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun _ => Ext.fin 0
  · exact fun _ => Ext.fin 0
  · exact fun j => Ext.fin (valueWord (j.1.val/128%64))

def start : State Ext where
  mem := fun q a =>
    if q = "v" then Cell.mk .bf16 (Ext.fin (valueWord (a/128%64)))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem sample : SampleMemory start.mem :=
  ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 131072 else 0

theorem bound (q : RegionName) (h : q ∈ (IO.FP.io Ext).buffers) : bounds q = 131072 := by
  simp [bounds, h]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*64*128] at j
      change TileShape.linearIndex [16*64*128] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "q" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [16*64*128] at j
      change TileShape.linearIndex [16*64*128] j < bounds "k"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "k" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [16*64*128] at j
      change TileShape.linearIndex [16*64*128] j < bounds "v"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "v" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [64*16*128] at j
    change TileShape.linearIndex [64*16*128] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "out" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro s
    exact Fin.elim0 s

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨_, rfl, by norm_num [standardBound]⟩
  · exact ⟨_, rfl, by norm_num [standardBound]⟩
  · exact ⟨_, rfl, by unfold valueWord aV; split_ifs <;> norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · rfl
  · rfl
  · change TileIndex [16*64*128] at j
    change start.mem "v" (TileShape.linearIndex [16*64*128] j) =
      Cell.mk .bf16 (Ext.fin (valueWord (j.1.val/128%64)))
    rw [show TileShape.linearIndex [16*64*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 4096 = materializedCell) (hr : b.mem "out" 4096 = onlineWord) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨4096, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨4096, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 4096) ≠ mapCell id (b.mem "out" 4096)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, onlineWord] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  have bq : 131072 ≤ bounds "q" := by rw [bound "q" (by simp [IO.FP.io, IO.core])]
  have bk : 131072 ≤ bounds "k" := by rw [bound "k" (by simp [IO.FP.io, IO.core])]
  have bv : 131072 ≤ bounds "v" := by rw [bound "v" (by simp [IO.FP.io, IO.core])]
  have bo : 131072 ≤ bounds "out" := by rw [bound "out" (by simp [IO.FP.io, IO.core])]
  obtain ⟨left, runL, safeL, obsL⟩ := run_original back bounds bq bk bv bo start sample
  obtain ⟨right, runR, safeR, obsR⟩ := run_candidate back bounds bq bk bv bo start sample
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, (⟨4096, by decide⟩, PUnit.unit), trivial,
    observed_ne left right obsL obsR⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
    rw [original_source]
    exact safeL
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
    rw [candidate_source]
    exact safeR
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody start = some left
    rw [original_source]
    exact runL
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody start = some right
    rw [candidate_source]
    exact runR

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_online_softmax.Rounded
