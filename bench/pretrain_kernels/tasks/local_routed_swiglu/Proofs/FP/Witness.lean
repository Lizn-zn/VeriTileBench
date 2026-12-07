import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.pretrain_kernels.tasks.local_routed_swiglu.Proofs.FP.WitnessWordsStage
import bench.pretrain_kernels.tasks.local_routed_swiglu.IO

namespace VeriTile.Triton.FP.RoutedSwiGLU
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Carrier bfOne bfZero)
noncomputable section
set_option maxRecDepth 13000
set_option maxHeartbeats 11500000
set_option linter.unusedSimpArgs false

def io (α : Type) := VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io α
def admissible {α : Type} := @VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.admissible α

def witnessVals : (io Carrier).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i=>Fin.elim0 i))
  · exact fun j=>Carrier.bf (payload j.1.val)
  · exact fun _=>Carrier.bf bfOne

def witnessBounds (region : RegionName) : Nat :=
  if region ∈ (io Carrier).buffers then 327680 else 0

theorem witness_in_bounds : (io Carrier).InBounds witnessBounds witnessVals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [witnessBounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [327680] at j
      change TileShape.linearIndex [327680] j < witnessBounds "input0"
      have bound : witnessBounds "input0" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [256] at j
      change TileShape.linearIndex [256] j < witnessBounds "input1"
      have bound : witnessBounds "input1" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
  · intro o j _
    fin_cases o
    change TileIndex [163840] at j
    change TileShape.linearIndex [163840] j < witnessBounds "out"
    have bound : witnessBounds "out" = 327680 := by
      simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
    have indexBound := j.1.isLt
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
    omega
  · intro k j _
    fin_cases k
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "vto_copy"
      have bound : witnessBounds "vto_copy" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "vsilu"
      have bound : witnessBounds "vsilu" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "vto_copy_1"
      have bound : witnessBounds "vto_copy_1" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "vmul"
      have bound : witnessBounds "vmul" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "vto_copy_2"
      have bound : witnessBounds "vto_copy_2" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "vmul_1"
      have bound : witnessBounds "vmul_1" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "candidate_vsilu"
      have bound : witnessBounds "candidate_vsilu" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "candidate_vmul"
      have bound : witnessBounds "candidate_vmul" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega
    · change TileIndex [163840] at j
      change TileShape.linearIndex [163840] j < witnessBounds "candidate_vmul_1"
      have bound : witnessBounds "candidate_vmul_1" = 327680 := by
        simp [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
      have indexBound := j.1.isLt
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,bound]
      omega


theorem witness_input_cells : (io Carrier).InputCells witnessVals witnessState := by
  intro i j _
  fin_cases i
  · change Cell.mk .bf16 (Carrier.bf (payload (TileShape.linearIndex [327680] j))) =
      Cell.mk .bf16 (Carrier.bf (payload j.1.val))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one,Nat.add_zero]
  · rfl

def source (candidate : Bool) := if candidate then candidateSource 163840 else originalSource 163840

theorem witness_safe (rest : Algebra Carrier) (candidate : Bool) :
    ScheduleSafe witnessBounds [{kernel:=source candidate,backend:=model rest,pids:=fun _=>0}] witnessState := by
  rw [scheduleSafe_singleton]
  cases candidate
  · apply original_safe (model rest) 163840 (by decide)
    all_goals norm_num [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]
  · apply candidate_safe (model rest) 163840 (by decide)
    all_goals norm_num [witnessBounds,io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.FP.io,VeriTile.Bench.PretrainKernels.local_routed_swiglu.IO.core]

theorem full_original (rest : Algebra Carrier) (n : Nat) (positive : 0<n) :
    ∃ t, run (model rest) (originalSource n).surfaceBody witnessState=some t ∧
      t.mem "out" 0 = Cell.mk .bf16 (.bf (expected Bool.false)) := by
  refine ⟨(originalExecution (model rest) n witnessState).val,
    (originalExecution (model rest) n witnessState).property,?_⟩
  have value := original_at_zero (model rest) n positive witnessState
  rw [gate_load,up_load,weight_load,value_at_zero] at value
  exact value

theorem full_candidate (rest : Algebra Carrier) (n : Nat) (positive : 0<n) :
    ∃ t, run (model rest) (candidateSource n).surfaceBody witnessState=some t ∧
      t.mem "out" 0 = Cell.mk .bf16 (.bf (expected Bool.true)) := by
  refine ⟨(candidateExecution (model rest) n witnessState).val,
    (candidateExecution (model rest) n witnessState).property,?_⟩
  have value := candidate_at_zero (model rest) n positive witnessState
  rw [gate_load,up_load,weight_load,value_at_zero] at value
  exact value

theorem witness_outputs (rest : Algebra Carrier) :
    ∃ left right,
      runSchedule [{kernel:=source Bool.false,backend:=model rest,pids:=fun _=>0}] witnessState=some left ∧
      runSchedule [{kernel:=source Bool.true,backend:=model rest,pids:=fun _=>0}] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (.bf (expected Bool.false)) ∧
      right.mem "out" 0=Cell.mk .bf16 (.bf (expected Bool.true)) := by
  obtain ⟨left,leftRun,leftCell⟩ := full_original rest 163840 (by decide)
  obtain ⟨right,rightRun,rightCell⟩ := full_candidate rest 163840 (by decide)
  refine ⟨left,right,?_,?_,leftCell,rightCell⟩
  · rw [runSchedule_singleton]
    exact leftRun
  · rw [runSchedule_singleton]
    exact rightRun

#axiomsClean witness_in_bounds
#axiomsClean witness_input_cells
#axiomsClean witness_safe
#axiomsClean full_original
#axiomsClean full_candidate
#axiomsClean witness_outputs
end
end VeriTile.Triton.FP.RoutedSwiGLU
