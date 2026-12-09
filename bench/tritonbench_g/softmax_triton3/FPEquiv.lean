import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.softmax_triton3.Proofs.SourceIO

/-! Public rounded-real FP equivalence for one row program of the (optionally masked)
softmax kernel and its guarded-reciprocal candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Pair
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The original source program on row `p`. -/
def sourceProgram (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (p : Nat) :
    IOProgram where
  kernel := softmax_kernel out inp mask stride n B hasMask
  layout := ⟨out, inp, mask, stride, n, B, hasMask, p⟩

/-- The guarded-reciprocal candidate program on row `p`. -/
def reciprocalProgram (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool)
    (p : Nat) : IOProgram where
  kernel := guarded_reciprocal_kernel out inp mask stride n B hasMask
  layout := ⟨out, inp, mask, stride, n, B, hasMask, p⟩

namespace IO.FP
/-- The masked input row and optional mask row of program `p`, and its output row. -/
def io (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (p : Nat) : ProgramIO Ext Ext :=
  windows (Pair.sourceIO Exact.back (sourceProgram out inp mask stride n B hasMask p))

/-- The existing launch conditions on the block size. -/
def admissible (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (p : Nat) (_xs : (io out inp mask stride n B hasMask p).Inputs) : Prop :=
  0 < B ∧ B < 2 ^ 32
end IO.FP

section
variable (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (p : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io out inp mask stride n B hasMask p) (IO.FP.admissible out inp mask stride n B hasMask p) where
  launches := fun _ => KernelLaunch.each
      [Pair.invocation Exact.back (sourceProgram out inp mask stride n B hasMask p)]
  outputPrecision := ((IO.FP.io out inp mask stride n B hasMask p).outputs.map (·.dtype))

/-- The candidate multiplies by a runtime-guarded reciprocal instead of dividing. -/
def candidate : RoundedKernelPair.Program (IO.FP.io out inp mask stride n B hasMask p) (IO.FP.admissible out inp mask stride n B hasMask p) where
  launches := fun _ => KernelLaunch.each
      [Pair.invocation Exact.back (reciprocalProgram out inp mask stride n B hasMask p)]
  outputPrecision := ((IO.FP.io out inp mask stride n B hasMask p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original out inp mask stride n B hasMask p ≡[R] candidate out inp mask stride n B hasMask p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem out inp mask stride n B hasMask p R

end

end
end VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
