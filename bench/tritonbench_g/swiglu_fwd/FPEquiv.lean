import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.swiglu_fwd.Proofs.SourceEquivalence
import bench.tritonbench_g.swiglu_fwd.IO

/-! Public rounded-real FP equivalence for one program of the SwiGLU forward kernel and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SwigluFwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.SwigluFwd.Whole
open VeriTile.Bench.TritonBenchG.SwigluFwd.FPProof
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The program `(row, tile)` of the given source kernel. -/
def job (kernel : ComputeKernel) (row tile : Nat) : Invocation Ext where
  kernel := kernel
  backend := Exact.back
  pids := fun ax => if ax = 0 then row else if ax = 1 then tile else 0

namespace IO.FP
/-- The masked X and Y tiles of program `(row, tile)` and its output tile. -/
def io (c : Layout) (B row tile : Nat) : ProgramIO Ext Ext :=
  windows (KernelPublic.io Exact.back id id c B row tile)

/-- No condition: the old theorem holds for all regions, strides and sizes. -/
def admissible (c : Layout) (B row tile : Nat) (_xs : (io c B row tile).Inputs) : Prop :=
  True
end IO.FP

section
variable (c : Layout) (B row tile : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c B row tile) (IO.FP.admissible c B row tile) where
  launches := fun _ => KernelLaunch.each
      [job (_swiglu_fwd_kernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B) row tile]
  outputPrecision := ((IO.FP.io c B row tile).outputs.map (·.dtype))

/-- The candidate commutes three integer row-stride products. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c B row tile) (IO.FP.admissible c B row tile) where
  launches := fun _ => KernelLaunch.each
      [job (_swiglu_fwd_kernel_index_commutedKernel c.X c.Y c.OUT c.sx c.sy c.so c.cols B)
        row tile]
  outputPrecision := ((IO.FP.io c B row tile).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c B row tile ≡[R] candidate c B row tile

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c B row tile R

end

end
end VeriTile.Bench.Repairs.SwigluFwd.RoundedFP
