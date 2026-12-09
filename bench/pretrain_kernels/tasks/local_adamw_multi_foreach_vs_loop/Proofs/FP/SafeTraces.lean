import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeOriginalPhases00
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeOriginalPhases01
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeOriginalPhases02
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeOriginalPhases03
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeOriginalPhases04
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeCandidatePhases00
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeCandidatePhases01
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeCandidatePhases02
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeCandidatePhases03
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeCandidatePhases04

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_trace_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (wide : Capacity bounds) (initial : State α) (t : OriginalTrace M initial) :
    Safety.traceSafeList (model M) bounds originalSource.surfaceBody initial := by
  rw [original_code]
  apply Sequence.Trace.safe t bounds
  intro j
  change Fin 290 at j
  let safe (i : Fin 290) : Prop :=
    Safety.traceSafeList (model M) bounds (originalKernels.get i).surfaceBody (t.states i.val)
  by_cases covered32 : j.val < 32
  · exact phase_in_interval safe 0 32 (by decide)
      (original_phase_safe_000 M bounds wide initial t) j (by omega) covered32
  by_cases covered64 : j.val < 64
  · exact phase_in_interval safe 32 32 (by decide)
      (original_phase_safe_032 M bounds wide initial t) j (by omega) covered64
  by_cases covered96 : j.val < 96
  · exact phase_in_interval safe 64 32 (by decide)
      (original_phase_safe_064 M bounds wide initial t) j (by omega) covered96
  by_cases covered128 : j.val < 128
  · exact phase_in_interval safe 96 32 (by decide)
      (original_phase_safe_096 M bounds wide initial t) j (by omega) covered128
  by_cases covered160 : j.val < 160
  · exact phase_in_interval safe 128 32 (by decide)
      (original_phase_safe_128 M bounds wide initial t) j (by omega) covered160
  by_cases covered192 : j.val < 192
  · exact phase_in_interval safe 160 32 (by decide)
      (original_phase_safe_160 M bounds wide initial t) j (by omega) covered192
  by_cases covered224 : j.val < 224
  · exact phase_in_interval safe 192 32 (by decide)
      (original_phase_safe_192 M bounds wide initial t) j (by omega) covered224
  by_cases covered256 : j.val < 256
  · exact phase_in_interval safe 224 32 (by decide)
      (original_phase_safe_224 M bounds wide initial t) j (by omega) covered256
  by_cases covered288 : j.val < 288
  · exact phase_in_interval safe 256 32 (by decide)
      (original_phase_safe_256 M bounds wide initial t) j (by omega) covered288
  have last := j.isLt
  exact phase_in_interval safe 288 2 (by decide)
    (original_phase_safe_288 M bounds wide initial t) j (by omega) last

#axiomsClean original_trace_safe

theorem candidate_trace_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (wide : Capacity bounds) (initial : State α) (t : CandidateTrace M initial) :
    Safety.traceSafeList (model M) bounds candidateSource.surfaceBody initial := by
  rw [candidate_code]
  apply Sequence.Trace.safe t bounds
  intro j
  change Fin 290 at j
  let safe (i : Fin 290) : Prop :=
    Safety.traceSafeList (model M) bounds (candidateKernels.get i).surfaceBody (t.states i.val)
  by_cases covered32 : j.val < 32
  · exact phase_in_interval safe 0 32 (by decide)
      (candidate_phase_safe_000 M bounds wide initial t) j (by omega) covered32
  by_cases covered64 : j.val < 64
  · exact phase_in_interval safe 32 32 (by decide)
      (candidate_phase_safe_032 M bounds wide initial t) j (by omega) covered64
  by_cases covered96 : j.val < 96
  · exact phase_in_interval safe 64 32 (by decide)
      (candidate_phase_safe_064 M bounds wide initial t) j (by omega) covered96
  by_cases covered128 : j.val < 128
  · exact phase_in_interval safe 96 32 (by decide)
      (candidate_phase_safe_096 M bounds wide initial t) j (by omega) covered128
  by_cases covered160 : j.val < 160
  · exact phase_in_interval safe 128 32 (by decide)
      (candidate_phase_safe_128 M bounds wide initial t) j (by omega) covered160
  by_cases covered192 : j.val < 192
  · exact phase_in_interval safe 160 32 (by decide)
      (candidate_phase_safe_160 M bounds wide initial t) j (by omega) covered192
  by_cases covered224 : j.val < 224
  · exact phase_in_interval safe 192 32 (by decide)
      (candidate_phase_safe_192 M bounds wide initial t) j (by omega) covered224
  by_cases covered256 : j.val < 256
  · exact phase_in_interval safe 224 32 (by decide)
      (candidate_phase_safe_224 M bounds wide initial t) j (by omega) covered256
  by_cases covered288 : j.val < 288
  · exact phase_in_interval safe 256 32 (by decide)
      (candidate_phase_safe_256 M bounds wide initial t) j (by omega) covered288
  have last := j.isLt
  exact phase_in_interval safe 288 2 (by decide)
    (candidate_phase_safe_288 M bounds wide initial t) j (by omega) last

#axiomsClean candidate_trace_safe

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
