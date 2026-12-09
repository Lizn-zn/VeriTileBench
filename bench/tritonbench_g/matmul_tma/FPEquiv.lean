import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.matmul_tma.Proofs.IOPair

/-! Public rounded-real FP equivalence for the single-block TMA matrix product and
its direct-output candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open FPValue
open Host
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The FP16 `A` and `B` blocks and the output block in the selected FP16 or FP32
precision. -/
def io (h : Shape) (f : Flags) : ProgramIO Ext Ext :=
  { inputs := PublicIO.inputChannels (params h f)
    outputs := PublicIO.outputChannels (params h f) f.half
    scratch := []
    buffers := [(params h f).a, (params h f).b, (params h f).c]
    read := PublicIO.read (params h f)
    inputMask := fun _ _ _ => True
    write := PublicIO.write (params h f) f.half
    outputMask := fun _ _ _ => True
    scratchWrite := fun k => k.elim0
    scratchMask := fun k => k.elim0
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- No discrete input condition beyond the shapes. -/
def admissible (h : Shape) (f : Flags) (_xs : (io h f).Inputs) : Prop :=
  True
end IO.FP

section
variable (h : Shape) (f : Flags)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h f) (IO.FP.admissible h f) where
  launches := fun _ => [.at (source (params h f) f.half) 0]
  outputPrecision := ((IO.FP.io h f).outputs.map (·.dtype))

/-- The candidate stores the output directly, without the explicit conversion. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h f) (IO.FP.admissible h f) where
  launches := fun _ => [.at (kernelDirectOutput h f) 0]
  outputPrecision := ((IO.FP.io h f).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h f ≡[R] candidate h f

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h f R

end

end
end VeriTile.Bench.TritonBenchG.MatmulTma.StaticCheckedV2.RoundedFP
