import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rotary_emb_nopad.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for one program of the uncached and cached rotary
embedding kernels and their Q-address-CSE candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelInterface
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The program `(pid0, pid1)` of the given source kernel. -/
def job (kernel : ComputeKernel) (pid0 pid1 : Nat) : Invocation Ext where
  kernel := kernel
  backend := Exact.back
  pids := fun ax => if ax = 0 then pid0 else pid1
  setPids := fun ax => ax == 0 || ax == 1

/-- The selected source kernel: cached or uncached, original or candidate. -/
def sourceOf (cached shared : Bool) (g : Geometry) : ComputeKernel :=
  match cached, shared with
  | Bool.false, Bool.false => Kernels.rotary_embedding_kernel (Typed.uLayout g.request)
  | Bool.false, Bool.true => Kernels.rotary_embedding_kernel_sharedKernel (Typed.uLayout g.request)
  | Bool.true, Bool.false => Kernels.fused_rotary_embedding_kernel_v2Kernel (Typed.cLayout g.request)
  | Bool.true, Bool.true =>
    Kernels.fused_rotary_embedding_kernel_v2_sharedKernel (Typed.cLayout g.request)

namespace IO.FP
/-- The Q/K payloads and coefficients read by the program (and, cached, the
context-length and page metadata), and the Q/K or Q/cache outputs it writes. -/
def io (cached : Bool) (g : Geometry) (pid0 pid1 : Nat) : ProgramIO Ext Ext :=
  match cached with
  | Bool.false => ofMemory (RotationIO.uMemory Ext g pid0 pid1)
  | Bool.true => ofMemory (RotationIO.cMemory Ext g pid0 pid1)

/-- The existing conditions: positive head counts (uncached), or an in-range
token and nonnegative metadata (cached). -/
def admissible (cached : Bool) (g : Geometry) (pid0 pid1 : Nat) (xs : (io cached g pid0 pid1).Inputs) : Prop :=
  match cached, xs with
  | Bool.false, _ => ∀ key, 0 < g.request.heads key
  | Bool.true, xs => pid1 < g.tokens ∧ RotationIO.MetadataDomain g xs
end IO.FP

section
variable (cached : Bool) (g : Geometry) (pid0 pid1 : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io cached g pid0 pid1) (IO.FP.admissible cached g pid0 pid1) where
  launches := fun _ => KernelLaunch.each [job (sourceOf cached Bool.false g) pid0 pid1]
  outputPrecision := ((IO.FP.io cached g pid0 pid1).outputs.map (·.dtype))

/-- The candidate shares the integer Q-address subexpressions. -/
def candidate : RoundedKernelPair.Program (IO.FP.io cached g pid0 pid1) (IO.FP.admissible cached g pid0 pid1) where
  launches := fun _ => KernelLaunch.each [job (sourceOf cached Bool.true g) pid0 pid1]
  outputPrecision := ((IO.FP.io cached g pid0 pid1).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original cached g pid0 pid1 ≡[R] candidate cached g pid0 pid1

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem cached g pid0 pid1 R

end

end
end VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
