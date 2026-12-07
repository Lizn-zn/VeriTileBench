import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.seeded_dropout.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for one program of the seeded dropout kernel and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SeededDropout.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The masked 1024-lane input tile of program `pid` and its output tile. -/
def io (k : SeedKind) (X O : RegionName) (n : Nat) (p : ℝ) (seed : SeedCarrier k) (pid : Nat) : ProgramIO Ext Ext :=
  windows (KernelPublic.io Exact.back k X O n p seed pid)

/-- The existing launch conditions: 32-bit size, `pid` in the grid, and the seed ABI. -/
def admissible (k : SeedKind) (X O : RegionName) (n : Nat) (p : ℝ) (seed : SeedCarrier k) (pid : Nat) (_xs : (io k X O n p seed pid).Inputs) : Prop :=
  n < 2 ^ 31 ∧ pid < gridCount n ∧ SeedABI k seed
end IO.FP

section
variable (k : SeedKind) (X O : RegionName) (n : Nat) (p : ℝ) (seed : SeedCarrier k) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io k X O n p seed pid) (IO.FP.admissible k X O n p seed pid) where
  launches := fun _ => [.at (kernel k X O n p seed) pid]
  outputPrecision := ((IO.FP.io k X O n p seed pid).outputs.map (·.dtype))

/-- The candidate commutes the natural block-index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io k X O n p seed pid) (IO.FP.admissible k X O n p seed pid) where
  launches := fun _ => [.at (indexCommutedKernel k X O n p seed) pid]
  outputPrecision := ((IO.FP.io k X O n p seed pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original k X O n p seed pid ≡[R] candidate k X O n p seed pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem k X O n p seed pid R

end

end
end VeriTile.Bench.Repairs.SeededDropout.RoundedFP
