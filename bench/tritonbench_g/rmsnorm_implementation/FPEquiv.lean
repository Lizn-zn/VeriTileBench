import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.rmsnorm_implementation.Proofs.FPInterface
import bench.tritonbench_g.rmsnorm_implementation.IO

/-! Public rounded-real FP equivalence for one row program of the RMSNorm kernel and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsnormImplementation.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `(p₀, p₁)` (batch, row) of the given kernel. -/
def launch (k : ComputeKernel) (p₀ p₁ : Nat) : KernelLaunch :=
  ⟨k, [{ pids := fun ax => if ax = 0 then p₀ else if ax = 1 then p₁ else 0 }]⟩

namespace IO.FP
/-- The program's strided FP32 input row, the weight vector and its strided output row (the
existing single-row IO). -/
def io (sxb sxm sxk sw sob som sok n : Nat) (eps : ℝ) (p₀ p₁ : Nat) : ProgramIO Ext Ext :=
  ofAlgorithmAt (ukernelWindows (Interface.rowIO Bool.false sxb sxm sxk sw sob som sok n eps))
    (fun ax => if ax = 0 then p₀ else if ax = 1 then p₁ else 0) (fun _ => .fp32) (fun _ => .fp32)

/-- No condition on the inputs. -/
def admissible (sxb sxm sxk sw sob som sok n : Nat) (eps : ℝ) (p₀ p₁ : Nat) (_xs : (io sxb sxm sxk sw sob som sok n eps p₀ p₁).Inputs) : Prop :=
  True
end IO.FP

section
variable (sxb sxm sxk sw sob som sok n B : Nat) (eps : ℝ) (p₀ p₁ : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io sxb sxm sxk sw sob som sok n eps p₀ p₁) (IO.FP.admissible sxb sxm sxk sw sob som sok n eps p₀ p₁) where
  launches := fun _ => [launch (kernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) p₀ p₁]
  outputPrecision := ((IO.FP.io sxb sxm sxk sw sob som sok n eps p₀ p₁).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io sxb sxm sxk sw sob som sok n eps p₀ p₁) (IO.FP.admissible sxb sxm sxk sw sob som sok n eps p₀ p₁) where
  launches := fun _ => [launch (indexCommutedKernel "x" "weights" "out" sxb sxm sxk sw sob som sok n B eps) p₀ p₁]
  outputPrecision := ((IO.FP.io sxb sxm sxk sw sob som sok n eps p₀ p₁).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original sxb sxm sxk sw sob som sok n B eps p₀ p₁ ≡[R] candidate sxb sxm sxk sw sob som sok n B eps p₀ p₁

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem sxb sxm sxk sw sob som sok n B eps p₀ p₁ R

end

end
end VeriTile.Bench.Repairs.RmsnormImplementation.RoundedFP
