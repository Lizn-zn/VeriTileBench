import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.ProbabilityValues
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.FullSafety
import bench.support.FP.Lemmas.MaskFill.Witness
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def io (α : Type) := VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.io α
def admissible {α : Type} := @VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.admissible α
def witnessVals : (io Carrier).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i=>Fin.elim0 i)))
  · exact fun _=>value16 zero16
  · exact fun j=>value16 (keyWord j.1.val)
  · exact fun _=>value16 one16

def witnessBounds (q : RegionName) := if q∈(io Carrier).buffers then 32768 else 0

theorem witness_in_bounds : (io Carrier).InBounds witnessBounds witnessVals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro q outside
    simp only [witnessBounds,if_neg outside]
  · intro i j active
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < witnessBounds "q"
      have bound : witnessBounds "q"=32768 := by
        simp [witnessBounds,io,VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.io,
          VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.core]
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound] using j.1.isLt
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < witnessBounds "k"
      have bound : witnessBounds "k"=32768 := by
        simp [witnessBounds,io,VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.io,
          VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.core]
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound] using j.1.isLt
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < witnessBounds "v"
      have bound : witnessBounds "v"=32768 := by
        simp [witnessBounds,io,VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.io,
          VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.core]
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound] using j.1.isLt
  · intro o j active
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < witnessBounds "out"
    have bound : witnessBounds "out"=32768 := by
      simp [witnessBounds,io,VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.io,
        VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.core]
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound] using j.1.isLt
  · intro k j active
    fin_cases k

theorem witness_input_cells : (io Carrier).InputCells witnessVals witnessState := by
  intro i j active
  fin_cases i
  · change Cell.mk .bf16 (value16 zero16)=Cell.mk .bf16 (value16 zero16)
    rfl
  · change Cell.mk .bf16 (value16 (keyWord (TileShape.linearIndex [32768] j)))=
      Cell.mk .bf16 (value16 (keyWord j.1.val))
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
  · change Cell.mk .bf16 (value16 one16)=Cell.mk .bf16 (value16 one16)
    rfl

theorem witness_safe (rest : Algebra Carrier) (fill : Bool) :
    ScheduleSafe witnessBounds [{kernel:=source fill,backend:=model rest,pids:=fun _=>0}] witnessState := by
  rw [scheduleSafe_singleton]
  apply Generic.source_safe (model rest) (dotOracle rest) (dot_support rest) fill witnessBounds
  all_goals simp [witnessBounds,io,VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.FP.io,
    VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.IO.core]

def witnessExecution (rest : Algebra Carrier) (fill : Bool) :=
  Generic.execution (model rest) (dotOracle rest) (dot_support rest) fill 16 16 128 (by decide) witnessState

theorem output_cell (rest : Algebra Carrier) (fill : Bool) :
    (witnessExecution rest fill).val.mem "out" 0=Cell.mk .bf16 (value16 (if fill then one16 else nan16)) := by
  have readback:=Generic.execution_zero (model rest) (dotOracle rest) (dot_support rest) fill
    15 16 128 (by decide) (by decide) witnessState
  exact readback.trans (congrArg (Cell.mk .bf16) (output_value rest fill))

theorem witness_outputs (rest : Algebra Carrier) :
    ∃ left right,
      runSchedule [{kernel:=source Bool.false,backend:=model rest,pids:=fun _=>0}] witnessState=some left ∧
      runSchedule [{kernel:=source Bool.true,backend:=model rest,pids:=fun _=>0}] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (value16 nan16) ∧
      right.mem "out" 0=Cell.mk .bf16 (value16 one16) := by
  refine ⟨(witnessExecution rest Bool.false).val,(witnessExecution rest Bool.true).val,?_,?_,
    output_cell rest Bool.false,output_cell rest Bool.true⟩
  · simpa [source,runSchedule_singleton,Invocation.run,FP.Structural.exec,Invocation.initial,witnessState]
      using (witnessExecution rest Bool.false).property
  · simpa [source,runSchedule_singleton,Invocation.run,FP.Structural.exec,Invocation.initial,witnessState]
      using (witnessExecution rest Bool.true).property
#axiomsClean witness_in_bounds
#axiomsClean witness_input_cells
#axiomsClean witness_safe
#axiomsClean witnessExecution
#axiomsClean output_cell
#axiomsClean witness_outputs
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph

