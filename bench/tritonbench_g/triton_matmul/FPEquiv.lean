import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.triton_matmul.Proofs.Pair

/-! Public rounded-real FP equivalence for the FP16/E4M3 matrix product and its
shift-strength-reduced candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.TritonMatmul.FPValue
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder dot backend; only the memory layout and program ids are used. -/
private def anyDot : DotAcc Ext := ⟨fun _ _ _ _ _ _ _ _ _ _ _ c => c⟩

/-- Every program of the complete grid, with the source's grid size. -/
def jobs (g : Geometry) : List (Invocation Ext) :=
  (List.range (programs g.request)).map (PublicIO.invocation g Exact.back anyDot)

namespace IO.FP
/-- The strided A and B matrices and the C matrix, in the selected FP16 or E4M3
storage. -/
def io (g : Geometry) : ProgramIO Ext Ext :=
  windows (PublicIO.io g Exact.back anyDot [])

/-- The existing output-separation conditions. -/
def admissible (g : Geometry) (_xs : (io g).Inputs) : Prop :=
  g.C ≠ g.A ∧ g.C ≠ g.B
end IO.FP

section
variable (g : Geometry)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [.ofJobs (Source.typed g.request.parameters g.storage) (jobs g)]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

/-- The candidate uses exact group-width shift arithmetic at GROUP_SIZE_M=8. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [.ofJobs (CandidateSource.typed g.request.parameters g.storage) (jobs g)]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g ≡[R] candidate g

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g R

end

end
end VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.KernelOnly.RoundedFP
