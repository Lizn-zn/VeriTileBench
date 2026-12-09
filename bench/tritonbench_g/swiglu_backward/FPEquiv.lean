import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.swiglu_backward.Proofs.NativeIO

/-! Public rounded-real FP equivalence for the SwiGLU backward kernel and its
index-commuted candidate over the complete two-axis grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SwigluBackward.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.SwigluBackward
open Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid. -/
def launch (kernel : ComputeKernel) (c : Layout) (B : Nat) : KernelLaunch :=
  ⟨kernel, (grid c B).map fun tile =>
    { pids := fun ax => if ax = 0 then tile.1 else if ax = 1 then tile.2 else 0 }⟩

namespace IO.FP
/-- The complete `X`, `Y` and `DOUT` matrices and the `DX`, `DY` and (when
recomputing) `OUT` matrices. -/
def io (c : Layout) (B : Nat) (recompute : Bool) : ProgramIO Ext Ext :=
  windows (IO.swigluIO Exact.back id id c B recompute [])

/-- The existing conditions: a positive block and the output ownership layout. -/
def admissible (c : Layout) (B : Nat) (recompute : Bool) (_xs : (io c B recompute).Inputs) : Prop :=
  0 < B ∧ Ownership c recompute
end IO.FP

section
variable (c : Layout) (B : Nat) (recompute : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c B recompute) (IO.FP.admissible c B recompute) where
  launches := fun _ => [launch (_swiglu_bwd_kernel c.X c.Y c.DOUT c.OUT c.DX c.DY
    c.sx c.sy c.sd c.so c.sdx c.sdy c.cols B recompute) c B]
  outputPrecision := ((IO.FP.io c B recompute).outputs.map (·.dtype))

/-- The candidate commutes the integer address products. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c B recompute) (IO.FP.admissible c B recompute) where
  launches := fun _ => [launch (swiglu_bwd_commutedKernel c.X c.Y c.DOUT c.OUT c.DX c.DY
    c.sx c.sy c.sd c.so c.sdx c.sdy c.cols B recompute) c B]
  outputPrecision := ((IO.FP.io c B recompute).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c B recompute ≡[R] candidate c B recompute

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c B recompute R

end

end
end VeriTile.Bench.Repairs.SwigluBackward.RoundedFP
