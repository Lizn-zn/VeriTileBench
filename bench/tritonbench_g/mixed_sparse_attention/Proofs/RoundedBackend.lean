import bench.tritonbench_g.mixed_sparse_attention.FPEquiv
import bench.tritonbench_g.mixed_sparse_attention.Proofs.LegacyFPEquiv
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked
noncomputable section
set_option maxHeartbeats 7000000
set_option maxRecDepth 30000
abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def engine (r : Rounding) (plans : Plans) : Dot Ext where
  equal := Ext.eq
  apply := fun p o {_} {_} {_} {_} a b=>((model r plans).dotTyped p .fp16 .fp16 .fp32 o a b).getD (fun _=>.fin 0)

theorem dot_same (r : Rounding) (plans : Plans) :
    (Source.backend (model r plans) (engine r plans)).dotTyped=(model r plans).dotTyped := by
  funext p l rr o opts batch m k n a b
  cases l <;> try rfl
  all_goals cases rr <;> try rfl
  all_goals cases o <;> try rfl
  all_goals first | rfl | simp [Source.backend,engine,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format]

theorem backend_same (r : Rounding) (plans : Plans) : Source.backend (model r plans) (engine r plans)=model r plans := by
  let A:=model r plans
  have dotEq : (fun p l rr o opts batch m k n a b =>
    (Source.backend A (engine r plans)).dotTyped p l rr o opts (batch:=batch) (m:=m) (k:=k) (n:=n) a b) = @A.dotTyped := dot_same r plans
  have cmp : (Source.backend A (engine r plans)).compareEq=A.compareEq := rfl
  change { A with dotTyped := (Source.backend A (engine r plans)).dotTyped, compareEq := (Source.backend A (engine r plans)).compareEq }=A
  rw [dot_same,cmp]

#axiomsClean backend_same
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
