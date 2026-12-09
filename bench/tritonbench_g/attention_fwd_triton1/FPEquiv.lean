import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.attention_fwd_triton1.IO

/-! Public rounded-real FP equivalence for the chunked attention forward kernel
and its shifted candidate, one program per head.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked
open AttentionFwdTriton1.Whole001
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The Q, K, V inputs and the O output (with the optional H history) of the source call. -/
def io (c : Shape) (storeFlag : Bool) : ProgramIO Ext Ext :=
  ofMemory (KernelIO.memory Ext c storeFlag)

/-- No discrete input condition beyond the shapes. -/
def admissible (c : Shape) (storeFlag : Bool) (_vals : (io c storeFlag).Inputs) : Prop :=
  True
end IO.FP

section
variable (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c storeFlag) (IO.FP.admissible c storeFlag) where
  launches := fun _ => [⟨Program.kernel c scale storeFlag ifcond, (KernelIO.schedule Ext c scale storeFlag ifcond).map programOf⟩]
  outputPrecision := (List.replicate (KernelIO.outputs c).length .real)

/-- The candidate shifts the chunk loop as in the existing pair. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c storeFlag) (IO.FP.admissible c storeFlag) where
  launches := fun _ => [⟨Pair.kernel c scale storeFlag ifcond, (Pair.schedule Ext c scale storeFlag ifcond).map programOf⟩]
  outputPrecision := (List.replicate (KernelIO.outputs c).length .real)

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c scale storeFlag ifcond ≡[R] candidate c scale storeFlag ifcond

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c scale storeFlag ifcond R

end

end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
