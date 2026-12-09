import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Output
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
import bench.bug_detection.tasks.ben_chunked_reduction.IO

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 15500
set_option maxHeartbeats 9000000

def fixedSource (candidate : Bool) := source candidate 16
def io (α : Type) := VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.FP.io α
def admissible {α : Type} := @VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.FP.admissible α
def witnessBounds (q : RegionName) := if q ∈ (io Carrier).buffers then 32768 else 0

theorem x_bound : witnessBounds "x"=32768 := by
  simp [witnessBounds, io, VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.FP.io,
    VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.core]

theorem w_bound : witnessBounds "weight"=32768 := by
  simp [witnessBounds, io, VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.FP.io,
    VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.core]

theorem y_bound : witnessBounds "out"=32768 := by
  simp [witnessBounds, io, VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.FP.io,
    VeriTile.Bench.BugDetection.ben_chunked_reduction.IO.core]

def witnessVals : (io Carrier).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun j => value16 (sample (j.1.val % 2048))
  · exact fun _ => value32 weightWord

theorem witness_in_bounds : (io Carrier).InBounds witnessBounds witnessVals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [witnessBounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < witnessBounds "x"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound] using j.1.isLt
    · change TileIndex [2048] at j
      change TileShape.linearIndex [2048] j < witnessBounds "weight"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < witnessBounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,y_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem witness_input_cells : (io Carrier).InputCells witnessVals witnessState := by
  intro i j _
  fin_cases i
  · change Cell.mk .bf16 (value16 (sample (TileShape.linearIndex [32768] j % 2048))) =
      Cell.mk .bf16 (value16 (sample (j.1.val % 2048)))
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
  · rfl

def witnessExecution (rest : Algebra Carrier) (candidate : Bool) :
    {t : State Carrier // run (model rest) (fixedSource candidate).surfaceBody witnessState = some t} :=
  execution rest candidate 16

theorem witness_safe (rest : Algebra Carrier) (candidate : Bool) :
    ScheduleSafe witnessBounds [{kernel := fixedSource candidate,backend := model rest,pids := fun _ => 0}]
      witnessState := by
  rw [scheduleSafe_singleton]
  cases candidate
  · exact VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.safe (model rest) Bool.false 16 2048 2048.0 witnessBounds
      (by rw [x_bound] <;> decide)
      (by rw [w_bound] <;> decide)
      (by rw [y_bound] <;> decide) witnessState
  · exact candidate_safe (model rest) 16 witnessBounds
      (by rw [x_bound] <;> decide)
      (by rw [w_bound] <;> decide)
      (by rw [y_bound] <;> decide) witnessState

theorem witness_output_cell (rest : Algebra Carrier) (candidate : Bool) :
    (witnessExecution rest candidate).val.mem "out" 0 = Cell.mk .bf16 (value16 (outputWord candidate)) := by
  exact output_cell rest candidate 16 (0 : Fin 16) (0 : Fin 2048) rfl

theorem witness_outputs (rest : Algebra Carrier) :
    ∃ left right,
      runSchedule [{kernel := fixedSource Bool.false,backend := model rest,pids := fun _ => 0}] witnessState=some left ∧
      runSchedule [{kernel := fixedSource Bool.true,backend := model rest,pids := fun _ => 0}] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (value16 (outputWord Bool.false)) ∧
      right.mem "out" 0=Cell.mk .bf16 (value16 (outputWord Bool.true)) := by
  refine ⟨(witnessExecution rest Bool.false).val,(witnessExecution rest Bool.true).val,?_,?_,
    witness_output_cell rest Bool.false,witness_output_cell rest Bool.true⟩
  · rw [runSchedule_singleton]
    exact (witnessExecution rest Bool.false).property
  · rw [runSchedule_singleton]
    exact (witnessExecution rest Bool.true).property

#axiomsClean witness_in_bounds
#axiomsClean witness_input_cells
#axiomsClean witnessExecution
#axiomsClean witness_safe
#axiomsClean witness_output_cell
#axiomsClean witness_outputs
end
end VeriTile.Triton.FP.ChunkedReduction
