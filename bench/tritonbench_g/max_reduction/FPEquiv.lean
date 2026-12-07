import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.max_reduction.Proofs.SourceEquivalence
import bench.tritonbench_g.max_reduction.IO

/-! Public rounded-real FP equivalence for the three max-reduction kernels (first and
second stage, and the dimension reduction) and their integer-only variants, at one program.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MaxReduction.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Which of the three source kernels is launched. -/
inductive Stage where
  | first
  | second
  | dimension

/-- A placeholder engine: invocation backends are not used by launches. -/
def engine : Source.Engine Ext := ⟨default, fun _ _ => default, fun _ _ => (default, 0)⟩

/-- The single program `(p, k)` of the selected kernel, original or candidate. -/
def launch (candidate : Bool) (stage : Stage) (inp ov oi : RegionName)
    (M N K BM BN p k : Nat) : Invocation Ext :=
  match stage with
  | .first => PublicIO.stageLaunch engine Bool.false candidate inp ov N BN p
  | .second => PublicIO.stageLaunch engine Bool.true candidate inp ov N BN p
  | .dimension => PublicIO.dimensionLaunch engine candidate inp ov oi M N K BM BN p k

namespace IO.FP
/-- The masked input block (or strided dimension window) and the outputs of the
selected program: the stage result, or the value and signed-index rows. -/
def io (stage : Stage) (inp ov oi : RegionName) (M N K BM BN p k : Nat) : ProgramIO Ext Ext :=
  match stage with
  | .first => windows (PublicIO.stageIO engine Bool.false inp ov N BN p)
  | .second => windows (PublicIO.stageIO engine Bool.true inp ov N BN p)
  | .dimension => windows (PublicIO.dimensionIO engine id id inp ov oi M N K BM BN p k)

/-- The existing condition: a positive block width. -/
def admissible (stage : Stage) (inp ov oi : RegionName) (M N K BM BN p k : Nat) (_xs : (io stage inp ov oi M N K BM BN p k).Inputs) : Prop :=
  0 < BN
end IO.FP

section
variable (stage : Stage) (inp ov oi : RegionName) (M N K BM BN p k : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io stage inp ov oi M N K BM BN p k) (IO.FP.admissible stage inp ov oi M N K BM BN p k) where
  launches := fun _ => KernelLaunch.each [launch Bool.false stage inp ov oi M N K BM BN p k]
  outputPrecision := ((IO.FP.io stage inp ov oi M N K BM BN p k).outputs.map (·.dtype))

/-- The candidate commutes the integer index product (stage 2: complements the mask). -/
def candidate : RoundedKernelPair.Program (IO.FP.io stage inp ov oi M N K BM BN p k) (IO.FP.admissible stage inp ov oi M N K BM BN p k) where
  launches := fun _ => KernelLaunch.each [launch Bool.true stage inp ov oi M N K BM BN p k]
  outputPrecision := ((IO.FP.io stage inp ov oi M N K BM BN p k).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original stage inp ov oi M N K BM BN p k ≡[R] candidate stage inp ov oi M N K BM BN p k

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem stage inp ov oi M N K BM BN p k R

end

end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
