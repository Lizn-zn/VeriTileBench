import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages1
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate64_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate64.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate64Execution M initial).val := Option.some.inj (executed.symm.trans (candidate64Execution M initial).property)
  rw [same]
  simp only [candidate64Execution]
  rw [dense_frame 512 "candidate_vlerp" _ _ q offset outside]
#axiomsClean candidate64_frame_run

theorem candidate65_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate65.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate65Execution M initial).val := Option.some.inj (executed.symm.trans (candidate65Execution M initial).property)
  rw [same]
  simp only [candidate65Execution]
  rw [dense_frame 512 "candidate_vlerp_1" _ _ q offset outside]
#axiomsClean candidate65_frame_run

theorem candidate66_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate66.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate66Execution M initial).val := Option.some.inj (executed.symm.trans (candidate66Execution M initial).property)
  rw [same]
  simp only [candidate66Execution]
  rw [dense_frame 512 "candidate_vlerp_2" _ _ q offset outside]
#axiomsClean candidate66_frame_run

theorem candidate67_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate67.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate67Execution M initial).val := Option.some.inj (executed.symm.trans (candidate67Execution M initial).property)
  rw [same]
  simp only [candidate67Execution]
  rw [dense_frame 512 "candidate_vlerp_3" _ _ q offset outside]
#axiomsClean candidate67_frame_run

theorem candidate68_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate68.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate68Execution M initial).val := Option.some.inj (executed.symm.trans (candidate68Execution M initial).property)
  rw [same]
  simp only [candidate68Execution]
  rw [dense_frame 512 "candidate_vlerp_4" _ _ q offset outside]
#axiomsClean candidate68_frame_run

theorem candidate69_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate69.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate69Execution M initial).val := Option.some.inj (executed.symm.trans (candidate69Execution M initial).property)
  rw [same]
  simp only [candidate69Execution]
  rw [dense_frame 512 "candidate_vlerp_5" _ _ q offset outside]
#axiomsClean candidate69_frame_run

theorem candidate70_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate70.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate70Execution M initial).val := Option.some.inj (executed.symm.trans (candidate70Execution M initial).property)
  rw [same]
  simp only [candidate70Execution]
  rw [dense_frame 512 "candidate_vlerp_6" _ _ q offset outside]
#axiomsClean candidate70_frame_run

theorem candidate71_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate71.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate71Execution M initial).val := Option.some.inj (executed.symm.trans (candidate71Execution M initial).property)
  rw [same]
  simp only [candidate71Execution]
  rw [dense_frame 512 "candidate_vlerp_7" _ _ q offset outside]
#axiomsClean candidate71_frame_run

theorem candidate72_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate72.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate72Execution M initial).val := Option.some.inj (executed.symm.trans (candidate72Execution M initial).property)
  rw [same]
  simp only [candidate72Execution]
  rw [dense_frame 512 "candidate_vlerp_8" _ _ q offset outside]
#axiomsClean candidate72_frame_run

theorem candidate73_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate73.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate73Execution M initial).val := Option.some.inj (executed.symm.trans (candidate73Execution M initial).property)
  rw [same]
  simp only [candidate73Execution]
  rw [dense_frame 512 "candidate_vlerp_9" _ _ q offset outside]
#axiomsClean candidate73_frame_run

theorem candidate74_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate74.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate74Execution M initial).val := Option.some.inj (executed.symm.trans (candidate74Execution M initial).property)
  rw [same]
  simp only [candidate74Execution]
  rw [dense_frame 512 "candidate_vlerp_10" _ _ q offset outside]
#axiomsClean candidate74_frame_run

theorem candidate75_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate75.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate75Execution M initial).val := Option.some.inj (executed.symm.trans (candidate75Execution M initial).property)
  rw [same]
  simp only [candidate75Execution]
  rw [dense_frame 512 "candidate_vlerp_11" _ _ q offset outside]
#axiomsClean candidate75_frame_run

theorem candidate76_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate76.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate76Execution M initial).val := Option.some.inj (executed.symm.trans (candidate76Execution M initial).property)
  rw [same]
  simp only [candidate76Execution]
  rw [dense_frame 512 "candidate_vlerp_12" _ _ q offset outside]
#axiomsClean candidate76_frame_run

theorem candidate77_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate77.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate77Execution M initial).val := Option.some.inj (executed.symm.trans (candidate77Execution M initial).property)
  rw [same]
  simp only [candidate77Execution]
  rw [dense_frame 512 "candidate_vlerp_13" _ _ q offset outside]
#axiomsClean candidate77_frame_run

theorem candidate78_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate78.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate78Execution M initial).val := Option.some.inj (executed.symm.trans (candidate78Execution M initial).property)
  rw [same]
  simp only [candidate78Execution]
  rw [dense_frame 512 "candidate_vlerp_14" _ _ q offset outside]
#axiomsClean candidate78_frame_run

theorem candidate79_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate79.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate79Execution M initial).val := Option.some.inj (executed.symm.trans (candidate79Execution M initial).property)
  rw [same]
  simp only [candidate79Execution]
  rw [dense_frame 512 "candidate_vlerp_15" _ _ q offset outside]
#axiomsClean candidate79_frame_run

theorem candidate80_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate80.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate80Execution M initial).val := Option.some.inj (executed.symm.trans (candidate80Execution M initial).property)
  rw [same]
  simp only [candidate80Execution]
  rw [dense_frame 512 "candidate_vlerp_16" _ _ q offset outside]
#axiomsClean candidate80_frame_run

theorem candidate81_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate81.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate81Execution M initial).val := Option.some.inj (executed.symm.trans (candidate81Execution M initial).property)
  rw [same]
  simp only [candidate81Execution]
  rw [dense_frame 512 "candidate_vlerp_17" _ _ q offset outside]
#axiomsClean candidate81_frame_run

theorem candidate82_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate82.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate82Execution M initial).val := Option.some.inj (executed.symm.trans (candidate82Execution M initial).property)
  rw [same]
  simp only [candidate82Execution]
  rw [dense_frame 512 "candidate_vlerp_18" _ _ q offset outside]
#axiomsClean candidate82_frame_run

theorem candidate83_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate83.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate83Execution M initial).val := Option.some.inj (executed.symm.trans (candidate83Execution M initial).property)
  rw [same]
  simp only [candidate83Execution]
  rw [dense_frame 512 "candidate_vlerp_19" _ _ q offset outside]
#axiomsClean candidate83_frame_run

theorem candidate84_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate84.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate84Execution M initial).val := Option.some.inj (executed.symm.trans (candidate84Execution M initial).property)
  rw [same]
  simp only [candidate84Execution]
  rw [dense_frame 512 "candidate_vlerp_20" _ _ q offset outside]
#axiomsClean candidate84_frame_run

theorem candidate85_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate85.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate85Execution M initial).val := Option.some.inj (executed.symm.trans (candidate85Execution M initial).property)
  rw [same]
  simp only [candidate85Execution]
  rw [dense_frame 512 "candidate_vlerp_21" _ _ q offset outside]
#axiomsClean candidate85_frame_run

theorem candidate86_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate86.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate86Execution M initial).val := Option.some.inj (executed.symm.trans (candidate86Execution M initial).property)
  rw [same]
  simp only [candidate86Execution]
  rw [dense_frame 512 "candidate_vlerp_22" _ _ q offset outside]
#axiomsClean candidate86_frame_run

theorem candidate87_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate87.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate87Execution M initial).val := Option.some.inj (executed.symm.trans (candidate87Execution M initial).property)
  rw [same]
  simp only [candidate87Execution]
  rw [dense_frame 512 "candidate_vlerp_23" _ _ q offset outside]
#axiomsClean candidate87_frame_run

theorem candidate88_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate88.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate88Execution M initial).val := Option.some.inj (executed.symm.trans (candidate88Execution M initial).property)
  rw [same]
  simp only [candidate88Execution]
  rw [dense_frame 512 "candidate_vlerp_24" _ _ q offset outside]
#axiomsClean candidate88_frame_run

theorem candidate89_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate89.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate89Execution M initial).val := Option.some.inj (executed.symm.trans (candidate89Execution M initial).property)
  rw [same]
  simp only [candidate89Execution]
  rw [dense_frame 512 "candidate_vlerp_25" _ _ q offset outside]
#axiomsClean candidate89_frame_run

theorem candidate90_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate90.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate90Execution M initial).val := Option.some.inj (executed.symm.trans (candidate90Execution M initial).property)
  rw [same]
  simp only [candidate90Execution]
  rw [dense_frame 512 "candidate_vlerp_26" _ _ q offset outside]
#axiomsClean candidate90_frame_run

theorem candidate91_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate91.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate91Execution M initial).val := Option.some.inj (executed.symm.trans (candidate91Execution M initial).property)
  rw [same]
  simp only [candidate91Execution]
  rw [dense_frame 512 "candidate_vlerp_27" _ _ q offset outside]
#axiomsClean candidate91_frame_run

theorem candidate92_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate92.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate92Execution M initial).val := Option.some.inj (executed.symm.trans (candidate92Execution M initial).property)
  rw [same]
  simp only [candidate92Execution]
  rw [dense_frame 512 "candidate_vlerp_28" _ _ q offset outside]
#axiomsClean candidate92_frame_run

theorem candidate93_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate93.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate93Execution M initial).val := Option.some.inj (executed.symm.trans (candidate93Execution M initial).property)
  rw [same]
  simp only [candidate93Execution]
  rw [dense_frame 512 "candidate_vlerp_29" _ _ q offset outside]
#axiomsClean candidate93_frame_run

theorem candidate94_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate94.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate94Execution M initial).val := Option.some.inj (executed.symm.trans (candidate94Execution M initial).property)
  rw [same]
  simp only [candidate94Execution]
  rw [dense_frame 512 "candidate_vlerp_30" _ _ q offset outside]
#axiomsClean candidate94_frame_run

theorem candidate95_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate95.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vlerp_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate95Execution M initial).val := Option.some.inj (executed.symm.trans (candidate95Execution M initial).property)
  rw [same]
  simp only [candidate95Execution]
  rw [dense_frame 512 "candidate_vlerp_31" _ _ q offset outside]
#axiomsClean candidate95_frame_run

theorem candidate96_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate96.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_32" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate96Execution M initial).val := Option.some.inj (executed.symm.trans (candidate96Execution M initial).property)
  rw [same]
  simp only [candidate96Execution]
  rw [dense_frame 512 "candidate_vmul_32" _ _ q offset outside]
#axiomsClean candidate96_frame_run

theorem candidate97_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate97.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_33" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate97Execution M initial).val := Option.some.inj (executed.symm.trans (candidate97Execution M initial).property)
  rw [same]
  simp only [candidate97Execution]
  rw [dense_frame 512 "candidate_vmul_33" _ _ q offset outside]
#axiomsClean candidate97_frame_run

theorem candidate98_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate98.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_34" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate98Execution M initial).val := Option.some.inj (executed.symm.trans (candidate98Execution M initial).property)
  rw [same]
  simp only [candidate98Execution]
  rw [dense_frame 512 "candidate_vmul_34" _ _ q offset outside]
#axiomsClean candidate98_frame_run

theorem candidate99_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate99.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_35" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate99Execution M initial).val := Option.some.inj (executed.symm.trans (candidate99Execution M initial).property)
  rw [same]
  simp only [candidate99Execution]
  rw [dense_frame 512 "candidate_vmul_35" _ _ q offset outside]
#axiomsClean candidate99_frame_run

theorem candidate100_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate100.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_36" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate100Execution M initial).val := Option.some.inj (executed.symm.trans (candidate100Execution M initial).property)
  rw [same]
  simp only [candidate100Execution]
  rw [dense_frame 512 "candidate_vmul_36" _ _ q offset outside]
#axiomsClean candidate100_frame_run

theorem candidate101_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate101.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_37" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate101Execution M initial).val := Option.some.inj (executed.symm.trans (candidate101Execution M initial).property)
  rw [same]
  simp only [candidate101Execution]
  rw [dense_frame 512 "candidate_vmul_37" _ _ q offset outside]
#axiomsClean candidate101_frame_run

theorem candidate102_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate102.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_38" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate102Execution M initial).val := Option.some.inj (executed.symm.trans (candidate102Execution M initial).property)
  rw [same]
  simp only [candidate102Execution]
  rw [dense_frame 512 "candidate_vmul_38" _ _ q offset outside]
#axiomsClean candidate102_frame_run

theorem candidate103_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate103.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_39" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate103Execution M initial).val := Option.some.inj (executed.symm.trans (candidate103Execution M initial).property)
  rw [same]
  simp only [candidate103Execution]
  rw [dense_frame 512 "candidate_vmul_39" _ _ q offset outside]
#axiomsClean candidate103_frame_run

theorem candidate104_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate104.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_40" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate104Execution M initial).val := Option.some.inj (executed.symm.trans (candidate104Execution M initial).property)
  rw [same]
  simp only [candidate104Execution]
  rw [dense_frame 512 "candidate_vmul_40" _ _ q offset outside]
#axiomsClean candidate104_frame_run

theorem candidate105_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate105.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_41" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate105Execution M initial).val := Option.some.inj (executed.symm.trans (candidate105Execution M initial).property)
  rw [same]
  simp only [candidate105Execution]
  rw [dense_frame 512 "candidate_vmul_41" _ _ q offset outside]
#axiomsClean candidate105_frame_run

theorem candidate106_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate106.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_42" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate106Execution M initial).val := Option.some.inj (executed.symm.trans (candidate106Execution M initial).property)
  rw [same]
  simp only [candidate106Execution]
  rw [dense_frame 512 "candidate_vmul_42" _ _ q offset outside]
#axiomsClean candidate106_frame_run

theorem candidate107_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate107.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_43" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate107Execution M initial).val := Option.some.inj (executed.symm.trans (candidate107Execution M initial).property)
  rw [same]
  simp only [candidate107Execution]
  rw [dense_frame 512 "candidate_vmul_43" _ _ q offset outside]
#axiomsClean candidate107_frame_run

theorem candidate108_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate108.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_44" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate108Execution M initial).val := Option.some.inj (executed.symm.trans (candidate108Execution M initial).property)
  rw [same]
  simp only [candidate108Execution]
  rw [dense_frame 512 "candidate_vmul_44" _ _ q offset outside]
#axiomsClean candidate108_frame_run

theorem candidate109_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate109.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_45" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate109Execution M initial).val := Option.some.inj (executed.symm.trans (candidate109Execution M initial).property)
  rw [same]
  simp only [candidate109Execution]
  rw [dense_frame 512 "candidate_vmul_45" _ _ q offset outside]
#axiomsClean candidate109_frame_run

theorem candidate110_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate110.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_46" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate110Execution M initial).val := Option.some.inj (executed.symm.trans (candidate110Execution M initial).property)
  rw [same]
  simp only [candidate110Execution]
  rw [dense_frame 512 "candidate_vmul_46" _ _ q offset outside]
#axiomsClean candidate110_frame_run

theorem candidate111_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate111.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_47" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate111Execution M initial).val := Option.some.inj (executed.symm.trans (candidate111Execution M initial).property)
  rw [same]
  simp only [candidate111Execution]
  rw [dense_frame 512 "candidate_vmul_47" _ _ q offset outside]
#axiomsClean candidate111_frame_run

theorem candidate112_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate112.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_48" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate112Execution M initial).val := Option.some.inj (executed.symm.trans (candidate112Execution M initial).property)
  rw [same]
  simp only [candidate112Execution]
  rw [dense_frame 512 "candidate_vmul_48" _ _ q offset outside]
#axiomsClean candidate112_frame_run

theorem candidate113_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate113.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_49" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate113Execution M initial).val := Option.some.inj (executed.symm.trans (candidate113Execution M initial).property)
  rw [same]
  simp only [candidate113Execution]
  rw [dense_frame 512 "candidate_vmul_49" _ _ q offset outside]
#axiomsClean candidate113_frame_run

theorem candidate114_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate114.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_50" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate114Execution M initial).val := Option.some.inj (executed.symm.trans (candidate114Execution M initial).property)
  rw [same]
  simp only [candidate114Execution]
  rw [dense_frame 512 "candidate_vmul_50" _ _ q offset outside]
#axiomsClean candidate114_frame_run

theorem candidate115_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate115.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_51" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate115Execution M initial).val := Option.some.inj (executed.symm.trans (candidate115Execution M initial).property)
  rw [same]
  simp only [candidate115Execution]
  rw [dense_frame 512 "candidate_vmul_51" _ _ q offset outside]
#axiomsClean candidate115_frame_run

theorem candidate116_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate116.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_52" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate116Execution M initial).val := Option.some.inj (executed.symm.trans (candidate116Execution M initial).property)
  rw [same]
  simp only [candidate116Execution]
  rw [dense_frame 512 "candidate_vmul_52" _ _ q offset outside]
#axiomsClean candidate116_frame_run

theorem candidate117_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate117.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_53" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate117Execution M initial).val := Option.some.inj (executed.symm.trans (candidate117Execution M initial).property)
  rw [same]
  simp only [candidate117Execution]
  rw [dense_frame 512 "candidate_vmul_53" _ _ q offset outside]
#axiomsClean candidate117_frame_run

theorem candidate118_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate118.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_54" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate118Execution M initial).val := Option.some.inj (executed.symm.trans (candidate118Execution M initial).property)
  rw [same]
  simp only [candidate118Execution]
  rw [dense_frame 512 "candidate_vmul_54" _ _ q offset outside]
#axiomsClean candidate118_frame_run

theorem candidate119_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate119.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_55" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate119Execution M initial).val := Option.some.inj (executed.symm.trans (candidate119Execution M initial).property)
  rw [same]
  simp only [candidate119Execution]
  rw [dense_frame 512 "candidate_vmul_55" _ _ q offset outside]
#axiomsClean candidate119_frame_run

theorem candidate120_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate120.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_56" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate120Execution M initial).val := Option.some.inj (executed.symm.trans (candidate120Execution M initial).property)
  rw [same]
  simp only [candidate120Execution]
  rw [dense_frame 512 "candidate_vmul_56" _ _ q offset outside]
#axiomsClean candidate120_frame_run

theorem candidate121_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate121.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_57" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate121Execution M initial).val := Option.some.inj (executed.symm.trans (candidate121Execution M initial).property)
  rw [same]
  simp only [candidate121Execution]
  rw [dense_frame 512 "candidate_vmul_57" _ _ q offset outside]
#axiomsClean candidate121_frame_run

theorem candidate122_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate122.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_58" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate122Execution M initial).val := Option.some.inj (executed.symm.trans (candidate122Execution M initial).property)
  rw [same]
  simp only [candidate122Execution]
  rw [dense_frame 512 "candidate_vmul_58" _ _ q offset outside]
#axiomsClean candidate122_frame_run

theorem candidate123_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate123.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_59" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate123Execution M initial).val := Option.some.inj (executed.symm.trans (candidate123Execution M initial).property)
  rw [same]
  simp only [candidate123Execution]
  rw [dense_frame 512 "candidate_vmul_59" _ _ q offset outside]
#axiomsClean candidate123_frame_run

theorem candidate124_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate124.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_60" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate124Execution M initial).val := Option.some.inj (executed.symm.trans (candidate124Execution M initial).property)
  rw [same]
  simp only [candidate124Execution]
  rw [dense_frame 512 "candidate_vmul_60" _ _ q offset outside]
#axiomsClean candidate124_frame_run

theorem candidate125_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate125.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_61" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate125Execution M initial).val := Option.some.inj (executed.symm.trans (candidate125Execution M initial).property)
  rw [same]
  simp only [candidate125Execution]
  rw [dense_frame 512 "candidate_vmul_61" _ _ q offset outside]
#axiomsClean candidate125_frame_run

theorem candidate126_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate126.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_62" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate126Execution M initial).val := Option.some.inj (executed.symm.trans (candidate126Execution M initial).property)
  rw [same]
  simp only [candidate126Execution]
  rw [dense_frame 512 "candidate_vmul_62" _ _ q offset outside]
#axiomsClean candidate126_frame_run

theorem candidate127_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate127.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_63" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate127Execution M initial).val := Option.some.inj (executed.symm.trans (candidate127Execution M initial).property)
  rw [same]
  simp only [candidate127Execution]
  rw [dense_frame 512 "candidate_vmul_63" _ _ q offset outside]
#axiomsClean candidate127_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
