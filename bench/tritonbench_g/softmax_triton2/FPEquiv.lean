import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.softmax_triton2.Proofs.SourceIO

/-! Public rounded-real FP equivalence for one row program of the softmax kernel and
its guarded-reciprocal candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open GuardedReciprocal
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The masked strided input row of program `p` and its output row. -/
def io (out inp : RegionName) (ib ob ir ic orow oc n B p : Nat) : ProgramIO Ext Ext :=
  ofMemory (RowIO.memory Ext out inp ib ob ir ic orow oc n B p)

/-- The existing launch conditions on the block size. -/
def admissible (out inp : RegionName) (ib ob ir ic orow oc n B p : Nat) (_xs : (io out inp ib ob ir ic orow oc n B p).Inputs) : Prop :=
  0 < B ∧ B < 2 ^ 32
end IO.FP

section
variable (out inp : RegionName) (ib ob ir ic orow oc n B p : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io out inp ib ob ir ic orow oc n B p) (IO.FP.admissible out inp ib ob ir ic orow oc n B p) where
  launches := fun _ => KernelLaunch.each
      [invocation Exact.back (sourceProgram out inp ib ob ir ic orow oc n B p)]
  outputPrecision := ((IO.FP.io out inp ib ob ir ic orow oc n B p).outputs.map (·.dtype))

/-- The candidate multiplies by a runtime-guarded reciprocal instead of dividing. -/
def candidate : RoundedKernelPair.Program (IO.FP.io out inp ib ob ir ic orow oc n B p) (IO.FP.admissible out inp ib ob ir ic orow oc n B p) where
  launches := fun _ => KernelLaunch.each
      [invocation Exact.back (reciprocalProgram out inp ib ob ir ic orow oc n B p)]
  outputPrecision := ((IO.FP.io out inp ib ob ir ic orow oc n B p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original out inp ib ob ir ic orow oc n B p ≡[R] candidate out inp ib ob ir ic orow oc n B p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem out inp ib ob ir ic orow oc n B p R

end

end
end VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
