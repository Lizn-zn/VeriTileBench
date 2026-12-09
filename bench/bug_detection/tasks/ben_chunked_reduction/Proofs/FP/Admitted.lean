import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.ChunkPlan
import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Safety
import bench.bug_detection.tasks.ben_chunked_reduction.IO
import VeriTile.Triton.Float.InputBindingIO
import bench.support.FP.KernelReplay

/-! Execution facts shared by the rounded proof: both sources run, store the
same memory when their row totals agree, and leave cells outside the output
unchanged. -/
namespace VeriTile.Bench.BugDetection.ben_chunked_reduction
open VeriTile Triton FP.Structural FP.Equational
open FP.ChunkedReduction

namespace Admitted
noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 14000
set_option maxHeartbeats 3500000

omit [Inhabited α] in
private theorem bounds_of_io (vals : (IO.FP.io α).Inputs) (bounds : RegionName → Nat)
    (h : (IO.FP.io α).InBounds bounds vals) :
    32768 ≤ bounds "x" ∧ 2048 ≤ bounds "weight" ∧ 32768 ≤ bounds "out" := by
  exact ⟨h.2.1 (0 : Fin 2) ((32767 : Fin 32768),PUnit.unit) trivial,
    h.2.1 (1 : Fin 2) ((2047 : Fin 2048),PUnit.unit) trivial,
    h.2.2.1 (0 : Fin 1) ((32767 : Fin 32768),PUnit.unit) trivial⟩

open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (execution execution_mem)

omit [Inhabited α] in
private theorem outside_output (vals : (IO.FP.io α).Inputs) (r : RegionName) (a : Nat)
    (outside : (IO.FP.io α).Outside vals r a) :
    r ≠ "out" ∨ ∀ i : TileIndex [16,2048], a ≠ offset i := by
  by_cases hr : r = "out"
  · right
    subst r
    intro i
    let j : Fin 32768 := ⟨offset i, VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.matrix_bound i.1 i.2.1⟩
    have hout := (outside.1 (0 : Fin 1) (j,PUnit.unit) trivial).resolve_left (fun h => h rfl)
    change a ≠ TileShape.linearIndex [32768] (j,PUnit.unit) at hout
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using hout
  · exact Or.inl hr

omit [Inhabited α] in
private theorem stores_congr {ι : Type} (xs : List ι) (dst : ι → Nat)
    (a b : ι → α) (s t : State α) (values : a = b) (memory : s.mem = t.mem) :
    (xs.foldl (fun st i => st.write "out" (dst i) (.mk .bf16 (a i))) s).mem =
    (xs.foldl (fun st i => st.write "out" (dst i) (.mk .bf16 (b i))) t).mem := by
  simp only [FP.SiluExpansion.scatter_memory, values, memory]

/-- Keep the tile dimensions symbolic while composing the two source traces.
Their final stores use identical addresses and the common RMS suffix. -/
private theorem executions {rows width piece pieces : Nat} (B : Algebra α)
    (divisor : ℝ) (sameWidth : divisor = (width : ℝ)) (start : State α)
    (totals : VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares B rows width start =
      candidateTotals B rows width piece pieces start) :
    ∃ a b : State α,
      run B (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.source Bool.false rows width divisor).surfaceBody start = some a ∧
      run B (candidateSource rows width piece pieces).surfaceBody start = some b ∧
      a.mem = b.mem ∧
      ∀ (r : RegionName) (addr : Nat), (r ≠ "out" ∨ ∀ i : TileIndex [rows,width], addr ≠ offset i) →
        a.mem r addr = start.mem r addr := by
  inline_lets =>
    let left := execution B Bool.false rows width divisor start
    let right := candidateExecution B rows width piece pieces start
    refine ⟨left.val, right.val, left.property, right.property, ?_⟩
    have outputs : VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.result B Bool.false rows width divisor start =
        FP.ChunkedReduction.result B rows width width start (candidateTotals B rows width piece pieces start) := by
      unfold VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.result VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.normalized
      rw [totals, sameWidth]
      rfl
    let loop := loopFromSetup B rows width piece pieces start
    have lm := execution_mem B Bool.false rows width divisor start
    have rm := finish_mem B rows width piece pieces start loop.val
      (candidateTotals B rows width piece pieces start) loop.property.2
    change right.val.mem = _ at rm
    refine ⟨lm.trans ((stores_congr (TileShape.allIndices [rows,width]) offset _ _
      start loop.val outputs loop.property.2.mem.symm).trans rm.symm), ?_⟩
    intro r addr outside
    apply (congrFun (congrFun lm r) addr).trans
    apply State.scatter_frame
    exact outside.imp_right (fun h i _ => h i)

end
end Admitted
end VeriTile.Bench.BugDetection.ben_chunked_reduction
