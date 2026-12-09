import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Safety
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Traces
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Config
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def phaseIn (first count : Nat) (fits : first + count ≤ 290) (i : Fin count) : Fin 290 :=
  ⟨first + i.val, by have := i.isLt; omega⟩

theorem phase_in_interval (P : Fin 290 → Prop) (first count : Nat) (fits : first + count ≤ 290)
    (f : ∀ i : Fin count, P (phaseIn first count fits i))
    (j : Fin 290) (low : first ≤ j.val) (high : j.val < first + count) : P j := by
  let k : Fin count := ⟨j.val - first, by omega⟩
  have index : phaseIn first count fits k = j := by
    apply Fin.ext
    change first + (j.val - first) = j.val
    omega
  exact index ▸ f k

#axiomsClean phase_in_interval

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
