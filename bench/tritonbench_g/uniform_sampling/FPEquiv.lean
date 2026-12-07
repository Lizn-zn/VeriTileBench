import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.uniform_sampling.Proofs.PublicIO

/-! Public rounded-real FP equivalence for one program of the uniform sampler and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.UniformSampling.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.UniformSampling
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- No inputs; the four masked output rows of program `pid`. -/
def io (y : RegionName) (N : Nat) (seed offset : Int) (lower upper : Float32Bits)
    (B : Nat) (hB : Random.ArangeSizeDomain B) (pid : Nat) : ProgramIO Ext Ext :=
  windows (KernelPublic.io Exact.back y N seed offset lower upper B hB pid)

/-- The existing launch conditions and the signed 64-bit seed and offset. -/
def admissible (y : RegionName) (N : Nat) (seed offset : Int) (lower upper : Float32Bits)
    (B : Nat) (hB : Random.ArangeSizeDomain B) (pid : Nat) (_xs : (io y N seed offset lower upper B hB pid).Inputs) : Prop :=
  0 < N ∧ (B = 512 ∨ B = 1024) ∧ pid < SourceDomain.grid N B ∧
    Random.IntegerType.i64.inRange seed = Bool.true ∧
    Random.IntegerType.i64.inRange offset = Bool.true
end IO.FP

section
variable (y : RegionName) (N : Nat) (seed offset : Int) (lower upper : Float32Bits)
  (B : Nat) (hB : Random.ArangeSizeDomain B) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io y N seed offset lower upper B hB pid) (IO.FP.admissible y N seed offset lower upper B hB pid) where
  launches := fun _ => [.at (VeriTile.Bench.Repairs.UniformSampling.kernel y N seed offset lower upper B hB) pid]
  outputPrecision := ((IO.FP.io y N seed offset lower upper B hB pid).outputs.map (·.dtype))

/-- The candidate commutes the index arithmetic. -/
def candidate : RoundedKernelPair.Program (IO.FP.io y N seed offset lower upper B hB pid) (IO.FP.admissible y N seed offset lower upper B hB pid) where
  launches := fun _ => [.at (VeriTile.Bench.Repairs.UniformSampling.indexCommutedKernel y N seed offset lower upper B hB) pid]
  outputPrecision := ((IO.FP.io y N seed offset lower upper B hB pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original y N seed offset lower upper B hB pid ≡[R] candidate y N seed offset lower upper B hB pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem y N seed offset lower upper B hB pid R

end

end
end VeriTile.Bench.Repairs.UniformSampling.RoundedFP
