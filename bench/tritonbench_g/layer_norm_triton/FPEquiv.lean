import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.layer_norm_triton.IO
import bench.tritonbench_g.layer_norm_triton.Proofs.Support.KernelEntryAdapters

/-! Public rounded-real FP equivalence for the three layer-norm source stages (forward row,
grouped backward, final backward) and their candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The three source stages, each one program, as in the earlier statements. -/
inductive Stage where
  | forward (stride N B row : Nat) (eps : ℝ)
  | grouped (stride M N G B group : Nat)
  | final (M N BM BN pid : Nat)

/-- One launch of one program. -/
def single (k : ComputeKernel) (pid : Nat) : List KernelLaunch :=
  [⟨k, [{ pids := fun ax => if ax = 0 then pid else 0 }]⟩]

/-- Forward row: X, W and Bias in; Y, Mean and Rstd of the row out. -/
def forwardIO (stride N row : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := Interface.Forward.inputs N
      outputs := Interface.Forward.outputs N
      scratch := []
      buffers := ["X","W","Bias","Y","Mean","Rstd"]
      read := fun port _ => match port with
        | ⟨0,_⟩ => fun lane => row*stride+lane.1.val
        | ⟨1,_⟩ | ⟨2,_⟩ => fun lane => lane.1.val
        | ⟨n+3,h⟩ => False.elim (by simp [Interface.Forward.inputs] at h)
      inputMask := fun _ _ _ => True
      write := fun port _ => match port with
        | ⟨0,_⟩ => fun lane => row*stride+lane.1.val
        | ⟨1,_⟩ | ⟨2,_⟩ => fun _ => row
        | ⟨n+3,h⟩ => False.elim (by simp [Interface.Forward.outputs] at h)
      outputMask := fun _ _ _ => True
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

/-- Grouped backward: the full DX tensor (including unvisited rows) and the group's
partial DW/DB rows. -/
def groupedIO (stride M N B group : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := Interface.Grouped.inputs M N B
      outputs := Interface.Grouped.outputs M N B
      scratch := []
      buffers := ["X","DY","W","Mean","Rstd","DX","DW","DB"]
      read := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun lane => lane.1.val*stride+lane.2.1.val
        | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => fun lane => lane.1.val
        | ⟨5,_⟩ => fun lane => lane.1.val*stride+lane.2.1.val
        | ⟨n+6,h⟩ => False.elim (by simp [Interface.Grouped.inputs] at h)
      inputMask := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun lane => lane.2.1.val<N
        | ⟨2,_⟩ => fun lane => lane.1.val<N
        | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ => fun _ => True
        | ⟨n+6,h⟩ => False.elim (by simp [Interface.Grouped.inputs] at h)
      write := fun port _ => match port with
        | ⟨0,_⟩ => fun lane => lane.1.val*stride+lane.2.1.val
        | ⟨1,_⟩ | ⟨2,_⟩ => fun lane => group*N+lane.1.val
        | ⟨n+3,h⟩ => False.elim (by simp [Interface.Grouped.outputs] at h)
      outputMask := fun port _ => match port with
        | ⟨0,_⟩ => fun _ => True
        | ⟨1,_⟩ | ⟨2,_⟩ => fun lane => lane.1.val<N
        | ⟨n+3,h⟩ => False.elim (by simp [Interface.Grouped.outputs] at h)
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

/-- Final backward: the partial DW/DB rows in, one column tile of each sum out. -/
def finalIO (M N BN pid : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := Interface.Final.inputs M BN
      outputs := Interface.Final.outputs BN
      scratch := []
      buffers := ["DW","DB","FINAL_DW","FINAL_DB"]
      read := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun lane => lane.1.val*N+(pid*BN+lane.2.1.val)
        | ⟨n+2,h⟩ => False.elim (by simp [Interface.Final.inputs] at h)
      inputMask := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun lane => pid*BN+lane.2.1.val<N
        | ⟨n+2,h⟩ => False.elim (by simp [Interface.Final.inputs] at h)
      write := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun lane => pid*BN+lane.1.val
        | ⟨n+2,h⟩ => False.elim (by simp [Interface.Final.outputs] at h)
      outputMask := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun lane => pid*BN+lane.1.val<N
        | ⟨n+2,h⟩ => False.elim (by simp [Interface.Final.outputs] at h)
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

namespace IO.FP
/-- The selected stage's windows, copied from the earlier IO (the grouped stage compares
the whole DX tensor). -/
def io (stage : Stage) : ProgramIO Ext Ext :=
  match stage with
  | .forward stride N _ row _ => forwardIO stride N row
  | .grouped stride M N _ B group => groupedIO stride M N B group
  | .final M N _ BN pid => finalIO M N BN pid

/-- The earlier conditions: a positive width covered by the block (forward) and a positive
group count (grouped backward). -/
def admissible (stage : Stage) (_xs : (io stage).Inputs) : Prop :=
  match stage with
  | .forward _ N B _ _ => 0 < N ∧ N ≤ B
  | .grouped _ _ _ G _ _ => 0 < G
  | .final .. => True
end IO.FP

section
variable (stage : Stage)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io stage) (IO.FP.admissible stage) where
  launches := fun _ => match stage with
    | .forward stride N B row eps =>
        single (TypedSource.forward "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps) row
    | .grouped stride M N G B group =>
        single (TypedSource.groupedBackwardKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd"
          stride M N G B) group
    | .final M N BM BN pid =>
        single (TypedSource.finalBackwardKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN) pid
  outputPrecision := ((IO.FP.io stage).outputs.map (·.dtype))

/-- The candidate unrolls the forward loop once, and reorders the lifetimes of the two
backward stages. -/
def candidate : RoundedKernelPair.Program (IO.FP.io stage) (IO.FP.admissible stage) where
  launches := fun _ => match stage with
    | .forward stride N B row eps =>
        single (TypedSource.forwardCandidateKernel "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps) row
    | .grouped stride M N G B group =>
        single (TypedSource.groupedBackwardCandidateKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd"
          stride M N G B) group
    | .final M N BM BN pid =>
        single (TypedSource.finalBackwardCandidateKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN) pid
  outputPrecision := ((IO.FP.io stage).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original stage ≡[R] candidate stage

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem stage R

end

end
end VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP
