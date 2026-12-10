import bench.tritonbench_g.parallel_attention.FPEquiv
import bench.tritonbench_g.parallel_attention.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StatementCongruence
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ParallelAttention IOData
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
abbrev model (r : Rounding) (plans : RoundedExt.Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def dots (r : Rounding) (plans : RoundedExt.Plans) : DotPrimitive Ext := ⟨fun p o {_} {_} {_} {_} a b=>
  ((model r plans).dotWithOptions p o a b).getD (fun _=>.fin 0)⟩

abbrev old (r : Rounding) (plans : RoundedExt.Plans) := withDot (model r plans) (dots r plans)

@[simp] theorem dot_known (r : Rounding) (plans : RoundedExt.Plans) (p : Option ComputeDType) {batch : TileShape} {m k n : Nat}
    (a : Values Ext .real (batch++[m,k])) (b : Values Ext .real (batch++[k,n])) :
    (old r plans).dotWithOptions p {allowTF32:=some Bool.false} a b=(model r plans).dotWithOptions p {allowTF32:=some Bool.false} a b := by
  simp [old,withDot,dots,model,FP.ScalarReduction.algebra,algebraOf,dotSpec]
  split <;> simp

theorem forward_source (r : Rounding) (plans : RoundedExt.Plans) (c : ForwardConfig) (s : State Ext) :
  exec (model r plans) (forwardKernel c) s=exec (model r plans) (Fused.forward c) s ∧
  ∀ b,TraceSafe (model r plans) b (forwardKernel c) s↔TraceSafe (model r plans) b (Fused.forward c) s :=
  ⟨Fused.forward_run _ _ _,fun b=>Fused.forward_safe _ _ _ _⟩

#axiomsClean dot_known
#axiomsClean forward_source
end
end VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
