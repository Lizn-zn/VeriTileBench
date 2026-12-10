import bench.tritonbench_g.fused_recurrent_hgrn.Proofs.RoundedBackwardLoop
import bench.tritonbench_g.fused_recurrent_hgrn.Proofs.RoundedForward

namespace VeriTile.Bench.Repairs.FusedRecurrentHgrn
open VeriTile.Triton FP.Structural
namespace RoundedFP.Actual
noncomputable section
set_option maxHeartbeats 8000000
variable {α : Type} [Inhabited α]

def BackwardWrites (s : State α) (T D BD : Nat) (r : RegionName) (a : Nat) : Prop :=
  (r="dx" ∨ r="dg") ∧ ∃ t, t < T ∧ ∃ j, lane s BD j < D ∧ a=row s t T D BD j

theorem backward_complete (M : Algebra α) (s : State α) (T D BD : Nat) (U V : Bool) :
    ∃ q, run M (fused_recurrent_hgrn_bwd_kernel T D BD U V).surfaceBody s=some q ∧ q.pids=s.pids ∧
      (∀ t, t < T → ∀ j, lane s BD j < D →
        q.mem "dx" (row s t T D BD j)=
          .mk .real (cast32 M (reverseDx M s T D BD t (reverseValues M s V T D BD (T-1-t)) j))) ∧
      (∀ t, t < T → ∀ j, lane s BD j < D →
        q.mem "dg" (row s t T D BD j)=
          .mk .real (cast32 M (reverseDg M s U T D BD t (reverseValues M s V T D BD (T-1-t)) j))) ∧
      (∀ r a, ¬ BackwardWrites s T D BD r a → q.mem r a=s.mem r a) := by
  obtain ⟨q,he,P⟩ := backward_loop M s T D BD U V
  refine ⟨q,he,P.pids,?_,?_,?_⟩
  · intro t ht j hj
    have heq : T-1-(T-1-t)=t := by omega
    simpa only [heq] using P.historyX (T-1-t) (by omega) j hj
  · intro t ht j hj
    have heq : T-1-(T-1-t)=t := by omega
    simpa only [heq] using P.historyG (T-1-t) (by omega) j hj
  · intro r a miss
    apply P.frame r a
    by_cases hr : r="dx" ∨ r="dg"
    · right
      intro m hm j hj ha
      exact miss ⟨hr,T-1-m,by omega,j,hj,ha⟩
    · left
      simpa only [not_or] using hr

#axiomsClean backward_complete
end
end RoundedFP.Actual
end VeriTile.Bench.Repairs.FusedRecurrentHgrn
