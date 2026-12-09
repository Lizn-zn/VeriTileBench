import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages2
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate128_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate128.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate128Execution M initial).val := Option.some.inj (executed.symm.trans (candidate128Execution M initial).property)
  rw [same]
  simp only [candidate128Execution]
  rw [dense_frame 512 "candidate_vaddcmul" _ _ q offset outside]
#axiomsClean candidate128_frame_run

theorem candidate129_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate129.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate129Execution M initial).val := Option.some.inj (executed.symm.trans (candidate129Execution M initial).property)
  rw [same]
  simp only [candidate129Execution]
  rw [dense_frame 512 "candidate_vaddcmul_1" _ _ q offset outside]
#axiomsClean candidate129_frame_run

theorem candidate130_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate130.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate130Execution M initial).val := Option.some.inj (executed.symm.trans (candidate130Execution M initial).property)
  rw [same]
  simp only [candidate130Execution]
  rw [dense_frame 512 "candidate_vaddcmul_2" _ _ q offset outside]
#axiomsClean candidate130_frame_run

theorem candidate131_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate131.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate131Execution M initial).val := Option.some.inj (executed.symm.trans (candidate131Execution M initial).property)
  rw [same]
  simp only [candidate131Execution]
  rw [dense_frame 512 "candidate_vaddcmul_3" _ _ q offset outside]
#axiomsClean candidate131_frame_run

theorem candidate132_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate132.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate132Execution M initial).val := Option.some.inj (executed.symm.trans (candidate132Execution M initial).property)
  rw [same]
  simp only [candidate132Execution]
  rw [dense_frame 512 "candidate_vaddcmul_4" _ _ q offset outside]
#axiomsClean candidate132_frame_run

theorem candidate133_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate133.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate133Execution M initial).val := Option.some.inj (executed.symm.trans (candidate133Execution M initial).property)
  rw [same]
  simp only [candidate133Execution]
  rw [dense_frame 512 "candidate_vaddcmul_5" _ _ q offset outside]
#axiomsClean candidate133_frame_run

theorem candidate134_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate134.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate134Execution M initial).val := Option.some.inj (executed.symm.trans (candidate134Execution M initial).property)
  rw [same]
  simp only [candidate134Execution]
  rw [dense_frame 512 "candidate_vaddcmul_6" _ _ q offset outside]
#axiomsClean candidate134_frame_run

theorem candidate135_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate135.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate135Execution M initial).val := Option.some.inj (executed.symm.trans (candidate135Execution M initial).property)
  rw [same]
  simp only [candidate135Execution]
  rw [dense_frame 512 "candidate_vaddcmul_7" _ _ q offset outside]
#axiomsClean candidate135_frame_run

theorem candidate136_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate136.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate136Execution M initial).val := Option.some.inj (executed.symm.trans (candidate136Execution M initial).property)
  rw [same]
  simp only [candidate136Execution]
  rw [dense_frame 512 "candidate_vaddcmul_8" _ _ q offset outside]
#axiomsClean candidate136_frame_run

theorem candidate137_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate137.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate137Execution M initial).val := Option.some.inj (executed.symm.trans (candidate137Execution M initial).property)
  rw [same]
  simp only [candidate137Execution]
  rw [dense_frame 512 "candidate_vaddcmul_9" _ _ q offset outside]
#axiomsClean candidate137_frame_run

theorem candidate138_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate138.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate138Execution M initial).val := Option.some.inj (executed.symm.trans (candidate138Execution M initial).property)
  rw [same]
  simp only [candidate138Execution]
  rw [dense_frame 512 "candidate_vaddcmul_10" _ _ q offset outside]
#axiomsClean candidate138_frame_run

theorem candidate139_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate139.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate139Execution M initial).val := Option.some.inj (executed.symm.trans (candidate139Execution M initial).property)
  rw [same]
  simp only [candidate139Execution]
  rw [dense_frame 512 "candidate_vaddcmul_11" _ _ q offset outside]
#axiomsClean candidate139_frame_run

theorem candidate140_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate140.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate140Execution M initial).val := Option.some.inj (executed.symm.trans (candidate140Execution M initial).property)
  rw [same]
  simp only [candidate140Execution]
  rw [dense_frame 512 "candidate_vaddcmul_12" _ _ q offset outside]
#axiomsClean candidate140_frame_run

theorem candidate141_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate141.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate141Execution M initial).val := Option.some.inj (executed.symm.trans (candidate141Execution M initial).property)
  rw [same]
  simp only [candidate141Execution]
  rw [dense_frame 512 "candidate_vaddcmul_13" _ _ q offset outside]
#axiomsClean candidate141_frame_run

theorem candidate142_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate142.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate142Execution M initial).val := Option.some.inj (executed.symm.trans (candidate142Execution M initial).property)
  rw [same]
  simp only [candidate142Execution]
  rw [dense_frame 512 "candidate_vaddcmul_14" _ _ q offset outside]
#axiomsClean candidate142_frame_run

theorem candidate143_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate143.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate143Execution M initial).val := Option.some.inj (executed.symm.trans (candidate143Execution M initial).property)
  rw [same]
  simp only [candidate143Execution]
  rw [dense_frame 512 "candidate_vaddcmul_15" _ _ q offset outside]
#axiomsClean candidate143_frame_run

theorem candidate144_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate144.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate144Execution M initial).val := Option.some.inj (executed.symm.trans (candidate144Execution M initial).property)
  rw [same]
  simp only [candidate144Execution]
  rw [dense_frame 512 "candidate_vaddcmul_16" _ _ q offset outside]
#axiomsClean candidate144_frame_run

theorem candidate145_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate145.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate145Execution M initial).val := Option.some.inj (executed.symm.trans (candidate145Execution M initial).property)
  rw [same]
  simp only [candidate145Execution]
  rw [dense_frame 512 "candidate_vaddcmul_17" _ _ q offset outside]
#axiomsClean candidate145_frame_run

theorem candidate146_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate146.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate146Execution M initial).val := Option.some.inj (executed.symm.trans (candidate146Execution M initial).property)
  rw [same]
  simp only [candidate146Execution]
  rw [dense_frame 512 "candidate_vaddcmul_18" _ _ q offset outside]
#axiomsClean candidate146_frame_run

theorem candidate147_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate147.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate147Execution M initial).val := Option.some.inj (executed.symm.trans (candidate147Execution M initial).property)
  rw [same]
  simp only [candidate147Execution]
  rw [dense_frame 512 "candidate_vaddcmul_19" _ _ q offset outside]
#axiomsClean candidate147_frame_run

theorem candidate148_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate148.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate148Execution M initial).val := Option.some.inj (executed.symm.trans (candidate148Execution M initial).property)
  rw [same]
  simp only [candidate148Execution]
  rw [dense_frame 512 "candidate_vaddcmul_20" _ _ q offset outside]
#axiomsClean candidate148_frame_run

theorem candidate149_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate149.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate149Execution M initial).val := Option.some.inj (executed.symm.trans (candidate149Execution M initial).property)
  rw [same]
  simp only [candidate149Execution]
  rw [dense_frame 512 "candidate_vaddcmul_21" _ _ q offset outside]
#axiomsClean candidate149_frame_run

theorem candidate150_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate150.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate150Execution M initial).val := Option.some.inj (executed.symm.trans (candidate150Execution M initial).property)
  rw [same]
  simp only [candidate150Execution]
  rw [dense_frame 512 "candidate_vaddcmul_22" _ _ q offset outside]
#axiomsClean candidate150_frame_run

theorem candidate151_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate151.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate151Execution M initial).val := Option.some.inj (executed.symm.trans (candidate151Execution M initial).property)
  rw [same]
  simp only [candidate151Execution]
  rw [dense_frame 512 "candidate_vaddcmul_23" _ _ q offset outside]
#axiomsClean candidate151_frame_run

theorem candidate152_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate152.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate152Execution M initial).val := Option.some.inj (executed.symm.trans (candidate152Execution M initial).property)
  rw [same]
  simp only [candidate152Execution]
  rw [dense_frame 512 "candidate_vaddcmul_24" _ _ q offset outside]
#axiomsClean candidate152_frame_run

theorem candidate153_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate153.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate153Execution M initial).val := Option.some.inj (executed.symm.trans (candidate153Execution M initial).property)
  rw [same]
  simp only [candidate153Execution]
  rw [dense_frame 512 "candidate_vaddcmul_25" _ _ q offset outside]
#axiomsClean candidate153_frame_run

theorem candidate154_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate154.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate154Execution M initial).val := Option.some.inj (executed.symm.trans (candidate154Execution M initial).property)
  rw [same]
  simp only [candidate154Execution]
  rw [dense_frame 512 "candidate_vaddcmul_26" _ _ q offset outside]
#axiomsClean candidate154_frame_run

theorem candidate155_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate155.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate155Execution M initial).val := Option.some.inj (executed.symm.trans (candidate155Execution M initial).property)
  rw [same]
  simp only [candidate155Execution]
  rw [dense_frame 512 "candidate_vaddcmul_27" _ _ q offset outside]
#axiomsClean candidate155_frame_run

theorem candidate156_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate156.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate156Execution M initial).val := Option.some.inj (executed.symm.trans (candidate156Execution M initial).property)
  rw [same]
  simp only [candidate156Execution]
  rw [dense_frame 512 "candidate_vaddcmul_28" _ _ q offset outside]
#axiomsClean candidate156_frame_run

theorem candidate157_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate157.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate157Execution M initial).val := Option.some.inj (executed.symm.trans (candidate157Execution M initial).property)
  rw [same]
  simp only [candidate157Execution]
  rw [dense_frame 512 "candidate_vaddcmul_29" _ _ q offset outside]
#axiomsClean candidate157_frame_run

theorem candidate158_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate158.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate158Execution M initial).val := Option.some.inj (executed.symm.trans (candidate158Execution M initial).property)
  rw [same]
  simp only [candidate158Execution]
  rw [dense_frame 512 "candidate_vaddcmul_30" _ _ q offset outside]
#axiomsClean candidate158_frame_run

theorem candidate159_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate159.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcmul_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate159Execution M initial).val := Option.some.inj (executed.symm.trans (candidate159Execution M initial).property)
  rw [same]
  simp only [candidate159Execution]
  rw [dense_frame 512 "candidate_vaddcmul_31" _ _ q offset outside]
#axiomsClean candidate159_frame_run

theorem candidate160_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate160.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate160Execution M initial).val := Option.some.inj (executed.symm.trans (candidate160Execution M initial).property)
  rw [same]
  simp only [candidate160Execution]
  rw [dense_frame 512 "candidate_vsqrt" _ _ q offset outside]
#axiomsClean candidate160_frame_run

theorem candidate161_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate161.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate161Execution M initial).val := Option.some.inj (executed.symm.trans (candidate161Execution M initial).property)
  rw [same]
  simp only [candidate161Execution]
  rw [dense_frame 512 "candidate_vsqrt_1" _ _ q offset outside]
#axiomsClean candidate161_frame_run

theorem candidate162_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate162.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate162Execution M initial).val := Option.some.inj (executed.symm.trans (candidate162Execution M initial).property)
  rw [same]
  simp only [candidate162Execution]
  rw [dense_frame 512 "candidate_vsqrt_2" _ _ q offset outside]
#axiomsClean candidate162_frame_run

theorem candidate163_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate163.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate163Execution M initial).val := Option.some.inj (executed.symm.trans (candidate163Execution M initial).property)
  rw [same]
  simp only [candidate163Execution]
  rw [dense_frame 512 "candidate_vsqrt_3" _ _ q offset outside]
#axiomsClean candidate163_frame_run

theorem candidate164_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate164.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate164Execution M initial).val := Option.some.inj (executed.symm.trans (candidate164Execution M initial).property)
  rw [same]
  simp only [candidate164Execution]
  rw [dense_frame 512 "candidate_vsqrt_4" _ _ q offset outside]
#axiomsClean candidate164_frame_run

theorem candidate165_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate165.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate165Execution M initial).val := Option.some.inj (executed.symm.trans (candidate165Execution M initial).property)
  rw [same]
  simp only [candidate165Execution]
  rw [dense_frame 512 "candidate_vsqrt_5" _ _ q offset outside]
#axiomsClean candidate165_frame_run

theorem candidate166_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate166.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate166Execution M initial).val := Option.some.inj (executed.symm.trans (candidate166Execution M initial).property)
  rw [same]
  simp only [candidate166Execution]
  rw [dense_frame 512 "candidate_vsqrt_6" _ _ q offset outside]
#axiomsClean candidate166_frame_run

theorem candidate167_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate167.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate167Execution M initial).val := Option.some.inj (executed.symm.trans (candidate167Execution M initial).property)
  rw [same]
  simp only [candidate167Execution]
  rw [dense_frame 512 "candidate_vsqrt_7" _ _ q offset outside]
#axiomsClean candidate167_frame_run

theorem candidate168_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate168.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate168Execution M initial).val := Option.some.inj (executed.symm.trans (candidate168Execution M initial).property)
  rw [same]
  simp only [candidate168Execution]
  rw [dense_frame 512 "candidate_vsqrt_8" _ _ q offset outside]
#axiomsClean candidate168_frame_run

theorem candidate169_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate169.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate169Execution M initial).val := Option.some.inj (executed.symm.trans (candidate169Execution M initial).property)
  rw [same]
  simp only [candidate169Execution]
  rw [dense_frame 512 "candidate_vsqrt_9" _ _ q offset outside]
#axiomsClean candidate169_frame_run

theorem candidate170_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate170.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate170Execution M initial).val := Option.some.inj (executed.symm.trans (candidate170Execution M initial).property)
  rw [same]
  simp only [candidate170Execution]
  rw [dense_frame 512 "candidate_vsqrt_10" _ _ q offset outside]
#axiomsClean candidate170_frame_run

theorem candidate171_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate171.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate171Execution M initial).val := Option.some.inj (executed.symm.trans (candidate171Execution M initial).property)
  rw [same]
  simp only [candidate171Execution]
  rw [dense_frame 512 "candidate_vsqrt_11" _ _ q offset outside]
#axiomsClean candidate171_frame_run

theorem candidate172_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate172.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate172Execution M initial).val := Option.some.inj (executed.symm.trans (candidate172Execution M initial).property)
  rw [same]
  simp only [candidate172Execution]
  rw [dense_frame 512 "candidate_vsqrt_12" _ _ q offset outside]
#axiomsClean candidate172_frame_run

theorem candidate173_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate173.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate173Execution M initial).val := Option.some.inj (executed.symm.trans (candidate173Execution M initial).property)
  rw [same]
  simp only [candidate173Execution]
  rw [dense_frame 512 "candidate_vsqrt_13" _ _ q offset outside]
#axiomsClean candidate173_frame_run

theorem candidate174_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate174.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate174Execution M initial).val := Option.some.inj (executed.symm.trans (candidate174Execution M initial).property)
  rw [same]
  simp only [candidate174Execution]
  rw [dense_frame 512 "candidate_vsqrt_14" _ _ q offset outside]
#axiomsClean candidate174_frame_run

theorem candidate175_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate175.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate175Execution M initial).val := Option.some.inj (executed.symm.trans (candidate175Execution M initial).property)
  rw [same]
  simp only [candidate175Execution]
  rw [dense_frame 512 "candidate_vsqrt_15" _ _ q offset outside]
#axiomsClean candidate175_frame_run

theorem candidate176_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate176.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate176Execution M initial).val := Option.some.inj (executed.symm.trans (candidate176Execution M initial).property)
  rw [same]
  simp only [candidate176Execution]
  rw [dense_frame 512 "candidate_vsqrt_16" _ _ q offset outside]
#axiomsClean candidate176_frame_run

theorem candidate177_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate177.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate177Execution M initial).val := Option.some.inj (executed.symm.trans (candidate177Execution M initial).property)
  rw [same]
  simp only [candidate177Execution]
  rw [dense_frame 512 "candidate_vsqrt_17" _ _ q offset outside]
#axiomsClean candidate177_frame_run

theorem candidate178_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate178.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate178Execution M initial).val := Option.some.inj (executed.symm.trans (candidate178Execution M initial).property)
  rw [same]
  simp only [candidate178Execution]
  rw [dense_frame 512 "candidate_vsqrt_18" _ _ q offset outside]
#axiomsClean candidate178_frame_run

theorem candidate179_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate179.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate179Execution M initial).val := Option.some.inj (executed.symm.trans (candidate179Execution M initial).property)
  rw [same]
  simp only [candidate179Execution]
  rw [dense_frame 512 "candidate_vsqrt_19" _ _ q offset outside]
#axiomsClean candidate179_frame_run

theorem candidate180_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate180.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate180Execution M initial).val := Option.some.inj (executed.symm.trans (candidate180Execution M initial).property)
  rw [same]
  simp only [candidate180Execution]
  rw [dense_frame 512 "candidate_vsqrt_20" _ _ q offset outside]
#axiomsClean candidate180_frame_run

theorem candidate181_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate181.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate181Execution M initial).val := Option.some.inj (executed.symm.trans (candidate181Execution M initial).property)
  rw [same]
  simp only [candidate181Execution]
  rw [dense_frame 512 "candidate_vsqrt_21" _ _ q offset outside]
#axiomsClean candidate181_frame_run

theorem candidate182_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate182.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate182Execution M initial).val := Option.some.inj (executed.symm.trans (candidate182Execution M initial).property)
  rw [same]
  simp only [candidate182Execution]
  rw [dense_frame 512 "candidate_vsqrt_22" _ _ q offset outside]
#axiomsClean candidate182_frame_run

theorem candidate183_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate183.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate183Execution M initial).val := Option.some.inj (executed.symm.trans (candidate183Execution M initial).property)
  rw [same]
  simp only [candidate183Execution]
  rw [dense_frame 512 "candidate_vsqrt_23" _ _ q offset outside]
#axiomsClean candidate183_frame_run

theorem candidate184_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate184.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate184Execution M initial).val := Option.some.inj (executed.symm.trans (candidate184Execution M initial).property)
  rw [same]
  simp only [candidate184Execution]
  rw [dense_frame 512 "candidate_vsqrt_24" _ _ q offset outside]
#axiomsClean candidate184_frame_run

theorem candidate185_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate185.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate185Execution M initial).val := Option.some.inj (executed.symm.trans (candidate185Execution M initial).property)
  rw [same]
  simp only [candidate185Execution]
  rw [dense_frame 512 "candidate_vsqrt_25" _ _ q offset outside]
#axiomsClean candidate185_frame_run

theorem candidate186_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate186.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate186Execution M initial).val := Option.some.inj (executed.symm.trans (candidate186Execution M initial).property)
  rw [same]
  simp only [candidate186Execution]
  rw [dense_frame 512 "candidate_vsqrt_26" _ _ q offset outside]
#axiomsClean candidate186_frame_run

theorem candidate187_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate187.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate187Execution M initial).val := Option.some.inj (executed.symm.trans (candidate187Execution M initial).property)
  rw [same]
  simp only [candidate187Execution]
  rw [dense_frame 512 "candidate_vsqrt_27" _ _ q offset outside]
#axiomsClean candidate187_frame_run

theorem candidate188_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate188.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate188Execution M initial).val := Option.some.inj (executed.symm.trans (candidate188Execution M initial).property)
  rw [same]
  simp only [candidate188Execution]
  rw [dense_frame 512 "candidate_vsqrt_28" _ _ q offset outside]
#axiomsClean candidate188_frame_run

theorem candidate189_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate189.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate189Execution M initial).val := Option.some.inj (executed.symm.trans (candidate189Execution M initial).property)
  rw [same]
  simp only [candidate189Execution]
  rw [dense_frame 512 "candidate_vsqrt_29" _ _ q offset outside]
#axiomsClean candidate189_frame_run

theorem candidate190_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate190.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate190Execution M initial).val := Option.some.inj (executed.symm.trans (candidate190Execution M initial).property)
  rw [same]
  simp only [candidate190Execution]
  rw [dense_frame 512 "candidate_vsqrt_30" _ _ q offset outside]
#axiomsClean candidate190_frame_run

theorem candidate191_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate191.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vsqrt_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate191Execution M initial).val := Option.some.inj (executed.symm.trans (candidate191Execution M initial).property)
  rw [same]
  simp only [candidate191Execution]
  rw [dense_frame 512 "candidate_vsqrt_31" _ _ q offset outside]
#axiomsClean candidate191_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
