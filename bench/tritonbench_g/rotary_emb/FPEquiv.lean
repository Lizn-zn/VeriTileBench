import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rotary_emb.Proofs.Pair

/-! Public rounded-real FP equivalence for one program of the rotary embedding kernel
and its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RotaryEmb.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The program at `pids` of the given source kernel. -/
def job (kernel : ComputeKernel) (pids : Nat → Nat) : Invocation Ext where
  kernel := kernel
  backend := Exact.back
  pids := pids

namespace IO.FP
/-- The Q/K halves and cosine/sine coefficients read by the program, and its four
output halves. -/
def io (shape : Shape) (pids : Nat → Nat) : ProgramIO Ext Ext :=
  ofMemory (RotaryIO.memory (A := Ext) shape pids)

/-- The existing condition: a valid shape. -/
def admissible (shape : Shape) (pids : Nat → Nat) (_xs : (io shape pids).Inputs) : Prop :=
  shape.Valid
end IO.FP

section
variable (shape : Shape) (pids : Nat → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io shape pids) (IO.FP.admissible shape pids) where
  launches := fun _ => KernelLaunch.each [job (Kernels._rotary_kernel (Typed.layout shape)) pids]
  outputPrecision := ((IO.FP.io shape pids).outputs.map (·.dtype))

/-- The candidate commutes the integer head-block multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io shape pids) (IO.FP.admissible shape pids) where
  launches := fun _ => KernelLaunch.each [job (Candidate.optimized (Typed.layout shape)) pids]
  outputPrecision := ((IO.FP.io shape pids).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original shape pids ≡[R] candidate shape pids

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem shape pids R

end

end
end VeriTile.Bench.Repairs.RotaryEmb.RoundedFP
