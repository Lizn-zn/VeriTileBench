import bench.tritonbench_g.rms_rbe_matmul.Proofs.RoundedConnection
import bench.tritonbench_g.rms_rbe_matmul.Proofs.RoundedGrid
import bench.tritonbench_g.rms_rbe_matmul.Proofs.RoundedWitness

namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul
open scoped VeriTile.Spec
noncomputable section

specification equivalence (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) (R : Rules) :
    original fp8 B p ≡[R] candidate fp8 B p :=
  equivalence_of_backend fp8 B p R (fun r _ plans => ⟨actualOps r plans, source_congr r plans fp8 p⟩)

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
