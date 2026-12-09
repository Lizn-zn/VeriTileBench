import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.attention_llama.Proofs.WholePair

/-! Public rounded-real FP equivalence for the complete attention grid and its carry-first
normalizer candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.Source
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every physical CTA of the original two-dimensional grid, with `sm_scale` as its
scalar argument. -/
def launch (k : ComputeKernel) (B : Nat) (c : Config) (scale : Ext) : KernelLaunch :=
  ⟨k, List.ofFn fun i =>
    let p := NativeIO.program B c i
    { arguments := [⟨"sm_scale", .real, [], fun _ => scale⟩],
      pids := fun ax => if ax = 0 then p.1.val else if ax = 1 then p.2.val else 0 }⟩

namespace IO.FP
/-- The FP16 query, FP16 or signed-byte E5M2 key and value roles, and the FP16 output, at
the original strides (the earlier native memory layout). -/
def io (B : Nat) (c : Config) : ProgramIO Ext Ext :=
  ofMemory (IOLayout.memory Ext B c)

/-- The existing conditions: a supported head dimension, positive sizes, an injective
output layout and signed-byte E5M2 inputs when the FP8 path is selected. -/
def admissible (B : Nat) (c : Config) (xs : (io B c).Inputs) : Prop :=
  (c.D = 16 ∨ c.D = 32 ∨ c.D = 64 ∨ c.D = 128) ∧ 0 < c.D ∧ 0 < c.N ∧
    Function.Injective (IOLayout.output (B := B) c) ∧ IOLayout.nativeDomain B c xs
end IO.FP

section
variable (B : Nat) (c : Config) (scale : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io B c) (IO.FP.admissible B c) where
  launches := fun _ => [launch (Source.kernel c) B c scale]
  outputPrecision := ((IO.FP.io B c).outputs.map (·.dtype))

/-- The candidate adds the carried normalizer first: `l_prev + sum(p, 1)`. -/
def candidate : RoundedKernelPair.Program (IO.FP.io B c) (IO.FP.admissible B c) where
  launches := fun _ => [launch (CarrySource.kernel c) B c scale]
  outputPrecision := ((IO.FP.io B c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original B c scale ≡[R] candidate B c scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem B c scale R

end

end
end VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
