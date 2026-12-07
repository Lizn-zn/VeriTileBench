import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.matmul_persistent_triton.IO

/-! Public rounded-real FP equivalence for the persistent matrix product and its
reordered candidate over the complete persistent grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.MatmulPersistentTriton
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The strided `A` and `B` matrices and the strided output `C`, all in the
source-selected FP16 or FP8 storage. -/
def io (p : Core.Parameters) : ProgramIO Ext Ext :=
  { inputs := PublicData.inputs p
    outputs := PublicData.outputs p
    scratch := []
    buffers := ["A", "B", "C"]
    read := fun i _ => PublicData.read p i
    inputMask := fun _ _ _ => True
    write := fun i _ => PublicData.write p i
    outputMask := fun _ _ _ => True
    scratchWrite := fun i => Fin.elim0 i
    scratchMask := fun i => Fin.elim0 i
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing launch condition: at least one streaming multiprocessor. -/
def admissible (p : Core.Parameters) (_xs : (io p).Inputs) : Prop :=
  0 < p.problem.SMS
end IO.FP

section
variable (p : Core.Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.grid (Core.source p) p.problem.grid]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate reorders the scalar casts of the persistent tile loop. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.grid (Pair.candidate p) p.problem.grid]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.RoundedFP
