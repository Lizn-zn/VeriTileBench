import bench.tritonbench_g.layer_norm_liger.Proofs.ForwardResult
import bench.tritonbench_g.layer_norm_liger.Proofs.HostResults
import bench.tritonbench_g.layer_norm_liger.Proofs.Frame
import bench.tritonbench_g.layer_norm_liger.Proofs.ClosedFP
namespace VeriTile.Bench.Repairs.LayerNormLiger.Reader
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages (withSum softwareSum SumPrimitive)
open Logical ClosedFP
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000
alias forward_logical := VeriTile.Bench.Repairs.LayerNormLiger.Logical.forward_all_exec

alias backward_logical := VeriTile.Bench.Repairs.LayerNormLiger.Logical.backward_exec

alias host_dw := VeriTile.Bench.Repairs.LayerNormLiger.Logical.host_dw

alias host_db := VeriTile.Bench.Repairs.LayerNormLiger.Logical.host_db

alias coverage := VeriTile.Bench.Repairs.LayerNormLiger.Logical.dx_coverage

theorem forward_bits [Inhabited (FP.Value .fp32)] (rest : Algebra (FP.Value .fp32))
    (cfg : FP.Config) (literal : ℝ → FP.Value .fp32) (rsqrt32 : FP.Value .fp32 → FP.Value .fp32)
    (p : Forward.Parameters) (s : State (FP.Value .fp32)) :
    ∃ t, FP.Structural.exec (withSum (Forward.software rest cfg literal rsqrt32) (softwareSum cfg))
      (Forward.kernel p) s=some t ∧ t.mem=(forwardReference cfg literal rsqrt32 p s).mem := ClosedFP.forward_exec rest cfg literal rsqrt32 p s

theorem backward_bits [Inhabited (FP.Value .fp32)] (rest : Algebra (FP.Value .fp32))
    (cfg : FP.Config) (literal : ℝ → FP.Value .fp32) (rsqrt32 : FP.Value .fp32 → FP.Value .fp32)
    (p : Backward.Parameters) (s : State (FP.Value .fp32)) :
    ∃ t, FP.Structural.exec (withSum (Forward.software rest cfg literal rsqrt32) (softwareSum cfg))
      (Backward.kernel p) s=some t ∧ t.mem=(backwardReference cfg literal p s).mem := ClosedFP.backward_exec rest cfg literal rsqrt32 p s

theorem backward_frame {α : Type} [Inhabited α] (M : Algebra α) (R : SumPrimitive α)
    (p : Backward.Parameters) (s : State α) :
    ∃ t, FP.Structural.exec (withSum M R) (Backward.kernel p) s=some t ∧
      ∀ r o, Backward.Outside p s r o → t.mem r o=s.mem r o := Backward.complete_frame M R p s

#axiomsClean forward_logical
#axiomsClean backward_logical
#axiomsClean host_dw
#axiomsClean host_db
#axiomsClean coverage
#axiomsClean forward_bits
#axiomsClean backward_bits
#axiomsClean backward_frame
#specNonCircular Logical.mean avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular Logical.variance avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular Logical.y avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular Logical.dx avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular Logical.dw avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular Logical.db avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular ClosedFP.forwardReference avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]
#specNonCircular ClosedFP.backwardReference avoiding [Forward.kernel, Backward.kernel, Forward.reference, Backward.reference]

#auditStmt forward_logical
#auditStmt backward_logical
end
end VeriTile.Bench.Repairs.LayerNormLiger.Reader
