import bench.bug_detection.tasks.rmsnorm_w_fp16_roundtrip.Proofs.FP.Values
import bench.bug_detection.tasks.rmsnorm_w_fp16_roundtrip.IO

namespace VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph
open VeriTile.Bench.Lemmas.RMSNorm VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier model scale value16 value32
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

def fixedSource (candidate : Bool) := source candidate 16 2048 2048.0
def io (α : Type) := VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.FP.io α
def admissible {α : Type} := @VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.FP.admissible α

def witnessVals : (io Carrier).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun _ => value16 x16
  · exact fun _ => value32 weight32

def witnessBounds (q : RegionName) := if q ∈ (io Carrier).buffers then 32768 else 0

theorem x_bound : witnessBounds "x"=32768 := by
  simp [witnessBounds, io, VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.FP.io,
    VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.core]

theorem w_bound : witnessBounds "weight"=32768 := by
  simp [witnessBounds, io, VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.FP.io,
    VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.core]

theorem y_bound : witnessBounds "out"=32768 := by
  simp [witnessBounds, io, VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.FP.io,
    VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.IO.core]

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
  fin_cases i <;> rfl

def witnessExecution (rest : Algebra Carrier) (candidate : Bool) :
    {t : State Carrier // run (model rest) (fixedSource candidate).surfaceBody witnessState = some t} :=
  execution (model rest) candidate 16 2048 2048.0 witnessState

theorem witness_safe (rest : Algebra Carrier) (candidate : Bool) :
    ScheduleSafe witnessBounds [{kernel := fixedSource candidate,backend := model rest,pids := fun _ => 0}] witnessState := by
  rw [scheduleSafe_singleton]
  exact safe (model rest) candidate 16 2048 2048.0 witnessBounds
    (by rw [x_bound] <;> decide) (by rw [w_bound] <;> decide) (by rw [y_bound] <;> decide) witnessState

theorem witness_output_cell (rest : Algebra Carrier) (candidate : Bool) :
    (witnessExecution rest candidate).val.mem "out" 0 = Cell.mk .bf16 (value16 (expected candidate)) := by
  let index : TileIndex [16,2048] := ((0 : Fin 16),(0 : Fin 2048),PUnit.unit)
  have formula := output_cell (model rest) candidate 16 2048 2048.0 witnessState index
  have expectedValue : result (model rest) candidate 16 2048 2048.0 witnessState index =
      value16 (expected candidate) := by
    rw [show (2048.0 : ℝ) = 2048 by norm_num]
    exact result_value rest candidate 16 index
  exact formula.trans (congrArg (Cell.mk .bf16) expectedValue)

theorem witness_outputs (rest : Algebra Carrier) :
    ∃ left right,
      runSchedule [{kernel := fixedSource Bool.false,backend := model rest,pids := fun _ => 0}] witnessState=some left ∧
      runSchedule [{kernel := fixedSource Bool.true,backend := model rest,pids := fun _ => 0}] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (value16 (expected Bool.false)) ∧
      right.mem "out" 0=Cell.mk .bf16 (value16 (expected Bool.true)) := by
  refine ⟨(witnessExecution rest Bool.false).val,(witnessExecution rest Bool.true).val,?_,?_,
    witness_output_cell rest Bool.false,witness_output_cell rest Bool.true⟩
  · rw [runSchedule_singleton]
    exact (witnessExecution rest Bool.false).property
  · rw [runSchedule_singleton]
    exact (witnessExecution rest Bool.true).property

#axiomsClean x_bound
#axiomsClean w_bound
#axiomsClean y_bound
#axiomsClean witness_in_bounds
#axiomsClean witness_input_cells
#axiomsClean witnessExecution
#axiomsClean witness_safe
#axiomsClean witness_output_cell
#axiomsClean witness_outputs
end
end VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph
