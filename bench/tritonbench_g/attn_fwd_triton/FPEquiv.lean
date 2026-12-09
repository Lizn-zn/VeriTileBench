import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.attn_fwd_triton.Proofs.PairIO

/-! Public rounded-real FP equivalence for the complete attention forward grid and its
quotient-remainder candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttnFwdTritonTileChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttnFwdTriton.TypedExecution
open VeriTile.Bench.Repairs.AttnFwdTritonTileChecked.ReadLocality
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with the existing program ids. -/
def jobs (p : Config) :=
  (NativeInterface.fullGrid p).map (NativeInterface.invocation p)

namespace IO.FP
/-- The five input tensors and scale vectors and the BF16 output tensor, at the existing
strided addresses (as in the earlier native IO). -/
def io (p : Config) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := NativeInterface.inputs p
      outputs := NativeInterface.outputs p
      scratch := []
      buffers := [p.Q,p.K,p.V,p.QS,p.KS,p.Out]
      read := fun i _ => NativeInterface.read p i
      inputMask := fun _ _ _ => True
      write := fun o _ => NativeInterface.write p o
      outputMask := fun _ _ _ => True
      scratchWrite := fun i => Fin.elim0 i
      scratchMask := fun i => Fin.elim0 i }

/-- The existing conditions: stage 3, an injective output layout and input addresses
separate from the output window. -/
def admissible (p : Config) (_xs : (io p).Inputs) : Prop :=
  p.stage = 3 ∧ NonOverlapping p ∧ Separated p
end IO.FP

section
variable (p : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (source p (AttnFwdTriton.HostShape.blockD p.headDim) Bool.false) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate computes a block index by quotient and remainder. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (PairConnection.kernel p (AttnFwdTriton.HostShape.blockD p.headDim)) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.AttnFwdTritonTileChecked.RoundedFP
