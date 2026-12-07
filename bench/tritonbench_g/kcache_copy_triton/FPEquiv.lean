import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.kcache_copy_triton.Proofs.Pair

/-! Public rounded-real FP equivalence for one program of the KV-cache copy and its
address-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.KcacheCopyTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The program with program ids `ids`. -/
def launch (kernel : ComputeKernel) (ids : Nat → Nat) : KernelLaunch :=
  ⟨kernel, [{ pids := ids }]⟩

namespace IO.FP
/-- The key row and sequence metadata of the program, and the cache block it writes. -/
def io (p : Source.Parameters) (ids : Nat → Nat) : ProgramIO Ext Ext :=
  windows (CopyIO.io Exact.back Bool.false p ids)

/-- No condition beyond the call. -/
def admissible (p : Source.Parameters) (ids : Nat → Nat) (_xs : (io p ids).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Source.Parameters) (ids : Nat → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p ids) (IO.FP.admissible p ids) where
  launches := fun _ => [launch (Source.kernel Bool.false p) ids]
  outputPrecision := ((IO.FP.io p ids).outputs.map (·.dtype))

/-- The candidate commutes the two scalar address summands. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p ids) (IO.FP.admissible p ids) where
  launches := fun _ => [launch (Source.commutedKernel p) ids]
  outputPrecision := ((IO.FP.io p ids).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ids ≡[R] candidate p ids

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p ids R

end

end
end VeriTile.Bench.Repairs.KcacheCopyTriton.RoundedFP
