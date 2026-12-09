import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.kv_cache_filling.Proofs.IONative

/-! Public rounded-real FP equivalence for one program of each KV-cache filling job and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.KvCacheFilling.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Placeholder quantization primitives; only the memory layout and program ids
are used. -/
private def anyOps : QuantProfile.Ops Ext :=
  ⟨fun _ => default, fun _ _ => default, fun _ _ => default, fun _ _ => default,
    fun _ _ => default, fun _ _ => default, fun _ _ => Bool.false, fun _ => 0,
    fun _ _ => default, fun _ _ => default⟩

/-- Program `pid` of a filling job. -/
def launch (version : Bool) (r : Request) (pid : Nat) : KernelLaunch :=
  .ofJobs (Shared.kernel version r) [Interface.invocation anyOps r version pid]

namespace IO.FP
/-- The source rows and destination metadata of job `j`, and the cache cells,
quantized payloads and metadata it writes. -/
def io (r : Request) (j : Job) (pid : Nat) : ProgramIO Ext Ext :=
  windows (Interface.programIO anyOps r j Bool.false pid)

/-- The existing request domain; the job is one of the request's jobs. -/
def admissible (r : Request) (j : Job) (pid : Nat) (_xs : (io r j pid).Inputs) : Prop :=
  Domain r ∧ j ∈ jobs r
end IO.FP

section
variable (r : Request) (j : Job) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io r j pid) (IO.FP.admissible r j pid) where
  launches := fun _ => [launch Bool.false r pid]
  outputPrecision := ((IO.FP.io r j pid).outputs.map (·.dtype))

/-- The candidate commutes the integer address product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io r j pid) (IO.FP.admissible r j pid) where
  launches := fun _ => [launch Bool.true r pid]
  outputPrecision := ((IO.FP.io r j pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original r j pid ≡[R] candidate r j pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem r j pid R

end

end
end VeriTile.Bench.Repairs.KvCacheFilling.RoundedFP
