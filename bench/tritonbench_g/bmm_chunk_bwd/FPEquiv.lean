import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.bmm_chunk_bwd.Proofs.KernelRewrite
import bench.tritonbench_g.bmm_chunk_bwd.IO

/-! Public rounded-real FP equivalence for the complete chunked-BMM backward grid and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.BmmChunkBwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkBwd
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with the existing program ids and fresh
registers. -/
def launch (kernel : ComputeKernel) (h : HostCall) (c : Tuning) : KernelLaunch :=
  .ofPrepared kernel ((PublicIO.jobs h c).map (PublicIO.invocation h c))

namespace IO.FP
/-- The Dout, A and residual input arrays and the strided output of the existing
Algorithm IO (its windows already span the grid and do not depend on the program
ids); Dout and A are FP32, the residual and output use the call's dtypes. -/
def io (h : HostCall) (c : Tuning) : ProgramIO Ext Ext :=
  ofAlgorithmAt (PublicIO.memory h c) (fun _ => 0)
    (fun i => if i.val = 2 then h.residualDType else .fp32) (fun _ => h.outputDType)

/-- No condition on the inputs. -/
def admissible (h : HostCall) (c : Tuning) (_xs : (io h c).Inputs) : Prop :=
  True
end IO.FP

section
variable (h : HostCall) (choice : Fin 9)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h (tuning choice)) (IO.FP.admissible h (tuning choice)) where
  launches := fun _ => [launch (Kernels.fp32Source h (tuning choice)) h (tuning choice)]
  outputPrecision := ((IO.FP.io h (tuning choice)).outputs.map (·.dtype))

/-- The candidate commutes the integer head-index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h (tuning choice)) (IO.FP.admissible h (tuning choice)) where
  launches := fun _ => [launch (Kernels.indexCommuted h (tuning choice)) h (tuning choice)]
  outputPrecision := ((IO.FP.io h (tuning choice)).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h choice ≡[R] candidate h choice

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h choice R

end

end
end VeriTile.Bench.Repairs.BmmChunkBwd.RoundedFP
