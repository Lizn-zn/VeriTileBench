import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages0
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate0.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate0Execution M initial).val := Option.some.inj (executed.symm.trans (candidate0Execution M initial).property)
  rw [same]
  simp only [candidate0Execution]
  rw [dense_frame 512 "candidate_vto_copy" _ _ q offset outside]
#axiomsClean candidate0_frame_run

theorem candidate1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate1.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate1Execution M initial).val := Option.some.inj (executed.symm.trans (candidate1Execution M initial).property)
  rw [same]
  simp only [candidate1Execution]
  rw [dense_frame 512 "candidate_vto_copy_1" _ _ q offset outside]
#axiomsClean candidate1_frame_run

theorem candidate2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate2.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate2Execution M initial).val := Option.some.inj (executed.symm.trans (candidate2Execution M initial).property)
  rw [same]
  simp only [candidate2Execution]
  rw [dense_frame 512 "candidate_vto_copy_2" _ _ q offset outside]
#axiomsClean candidate2_frame_run

theorem candidate3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate3.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate3Execution M initial).val := Option.some.inj (executed.symm.trans (candidate3Execution M initial).property)
  rw [same]
  simp only [candidate3Execution]
  rw [dense_frame 512 "candidate_vto_copy_3" _ _ q offset outside]
#axiomsClean candidate3_frame_run

theorem candidate4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate4.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate4Execution M initial).val := Option.some.inj (executed.symm.trans (candidate4Execution M initial).property)
  rw [same]
  simp only [candidate4Execution]
  rw [dense_frame 512 "candidate_vto_copy_4" _ _ q offset outside]
#axiomsClean candidate4_frame_run

theorem candidate5_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate5.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate5Execution M initial).val := Option.some.inj (executed.symm.trans (candidate5Execution M initial).property)
  rw [same]
  simp only [candidate5Execution]
  rw [dense_frame 512 "candidate_vto_copy_5" _ _ q offset outside]
#axiomsClean candidate5_frame_run

theorem candidate6_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate6.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate6Execution M initial).val := Option.some.inj (executed.symm.trans (candidate6Execution M initial).property)
  rw [same]
  simp only [candidate6Execution]
  rw [dense_frame 512 "candidate_vto_copy_6" _ _ q offset outside]
#axiomsClean candidate6_frame_run

theorem candidate7_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate7.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate7Execution M initial).val := Option.some.inj (executed.symm.trans (candidate7Execution M initial).property)
  rw [same]
  simp only [candidate7Execution]
  rw [dense_frame 512 "candidate_vto_copy_7" _ _ q offset outside]
#axiomsClean candidate7_frame_run

theorem candidate8_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate8.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate8Execution M initial).val := Option.some.inj (executed.symm.trans (candidate8Execution M initial).property)
  rw [same]
  simp only [candidate8Execution]
  rw [dense_frame 512 "candidate_vto_copy_8" _ _ q offset outside]
#axiomsClean candidate8_frame_run

theorem candidate9_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate9.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate9Execution M initial).val := Option.some.inj (executed.symm.trans (candidate9Execution M initial).property)
  rw [same]
  simp only [candidate9Execution]
  rw [dense_frame 512 "candidate_vto_copy_9" _ _ q offset outside]
#axiomsClean candidate9_frame_run

theorem candidate10_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate10.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate10Execution M initial).val := Option.some.inj (executed.symm.trans (candidate10Execution M initial).property)
  rw [same]
  simp only [candidate10Execution]
  rw [dense_frame 512 "candidate_vto_copy_10" _ _ q offset outside]
#axiomsClean candidate10_frame_run

theorem candidate11_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate11.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate11Execution M initial).val := Option.some.inj (executed.symm.trans (candidate11Execution M initial).property)
  rw [same]
  simp only [candidate11Execution]
  rw [dense_frame 512 "candidate_vto_copy_11" _ _ q offset outside]
#axiomsClean candidate11_frame_run

theorem candidate12_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate12.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate12Execution M initial).val := Option.some.inj (executed.symm.trans (candidate12Execution M initial).property)
  rw [same]
  simp only [candidate12Execution]
  rw [dense_frame 512 "candidate_vto_copy_12" _ _ q offset outside]
#axiomsClean candidate12_frame_run

theorem candidate13_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate13.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate13Execution M initial).val := Option.some.inj (executed.symm.trans (candidate13Execution M initial).property)
  rw [same]
  simp only [candidate13Execution]
  rw [dense_frame 512 "candidate_vto_copy_13" _ _ q offset outside]
#axiomsClean candidate13_frame_run

theorem candidate14_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate14.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate14Execution M initial).val := Option.some.inj (executed.symm.trans (candidate14Execution M initial).property)
  rw [same]
  simp only [candidate14Execution]
  rw [dense_frame 512 "candidate_vto_copy_14" _ _ q offset outside]
#axiomsClean candidate14_frame_run

theorem candidate15_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate15.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate15Execution M initial).val := Option.some.inj (executed.symm.trans (candidate15Execution M initial).property)
  rw [same]
  simp only [candidate15Execution]
  rw [dense_frame 512 "candidate_vto_copy_15" _ _ q offset outside]
#axiomsClean candidate15_frame_run

theorem candidate16_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate16.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate16Execution M initial).val := Option.some.inj (executed.symm.trans (candidate16Execution M initial).property)
  rw [same]
  simp only [candidate16Execution]
  rw [dense_frame 512 "candidate_vto_copy_16" _ _ q offset outside]
#axiomsClean candidate16_frame_run

theorem candidate17_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate17.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate17Execution M initial).val := Option.some.inj (executed.symm.trans (candidate17Execution M initial).property)
  rw [same]
  simp only [candidate17Execution]
  rw [dense_frame 512 "candidate_vto_copy_17" _ _ q offset outside]
#axiomsClean candidate17_frame_run

theorem candidate18_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate18.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate18Execution M initial).val := Option.some.inj (executed.symm.trans (candidate18Execution M initial).property)
  rw [same]
  simp only [candidate18Execution]
  rw [dense_frame 512 "candidate_vto_copy_18" _ _ q offset outside]
#axiomsClean candidate18_frame_run

theorem candidate19_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate19.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate19Execution M initial).val := Option.some.inj (executed.symm.trans (candidate19Execution M initial).property)
  rw [same]
  simp only [candidate19Execution]
  rw [dense_frame 512 "candidate_vto_copy_19" _ _ q offset outside]
#axiomsClean candidate19_frame_run

theorem candidate20_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate20.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate20Execution M initial).val := Option.some.inj (executed.symm.trans (candidate20Execution M initial).property)
  rw [same]
  simp only [candidate20Execution]
  rw [dense_frame 512 "candidate_vto_copy_20" _ _ q offset outside]
#axiomsClean candidate20_frame_run

theorem candidate21_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate21.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate21Execution M initial).val := Option.some.inj (executed.symm.trans (candidate21Execution M initial).property)
  rw [same]
  simp only [candidate21Execution]
  rw [dense_frame 512 "candidate_vto_copy_21" _ _ q offset outside]
#axiomsClean candidate21_frame_run

theorem candidate22_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate22.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate22Execution M initial).val := Option.some.inj (executed.symm.trans (candidate22Execution M initial).property)
  rw [same]
  simp only [candidate22Execution]
  rw [dense_frame 512 "candidate_vto_copy_22" _ _ q offset outside]
#axiomsClean candidate22_frame_run

theorem candidate23_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate23.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate23Execution M initial).val := Option.some.inj (executed.symm.trans (candidate23Execution M initial).property)
  rw [same]
  simp only [candidate23Execution]
  rw [dense_frame 512 "candidate_vto_copy_23" _ _ q offset outside]
#axiomsClean candidate23_frame_run

theorem candidate24_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate24.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate24Execution M initial).val := Option.some.inj (executed.symm.trans (candidate24Execution M initial).property)
  rw [same]
  simp only [candidate24Execution]
  rw [dense_frame 512 "candidate_vto_copy_24" _ _ q offset outside]
#axiomsClean candidate24_frame_run

theorem candidate25_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate25.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate25Execution M initial).val := Option.some.inj (executed.symm.trans (candidate25Execution M initial).property)
  rw [same]
  simp only [candidate25Execution]
  rw [dense_frame 512 "candidate_vto_copy_25" _ _ q offset outside]
#axiomsClean candidate25_frame_run

theorem candidate26_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate26.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate26Execution M initial).val := Option.some.inj (executed.symm.trans (candidate26Execution M initial).property)
  rw [same]
  simp only [candidate26Execution]
  rw [dense_frame 512 "candidate_vto_copy_26" _ _ q offset outside]
#axiomsClean candidate26_frame_run

theorem candidate27_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate27.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate27Execution M initial).val := Option.some.inj (executed.symm.trans (candidate27Execution M initial).property)
  rw [same]
  simp only [candidate27Execution]
  rw [dense_frame 512 "candidate_vto_copy_27" _ _ q offset outside]
#axiomsClean candidate27_frame_run

theorem candidate28_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate28.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate28Execution M initial).val := Option.some.inj (executed.symm.trans (candidate28Execution M initial).property)
  rw [same]
  simp only [candidate28Execution]
  rw [dense_frame 512 "candidate_vto_copy_28" _ _ q offset outside]
#axiomsClean candidate28_frame_run

theorem candidate29_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate29.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate29Execution M initial).val := Option.some.inj (executed.symm.trans (candidate29Execution M initial).property)
  rw [same]
  simp only [candidate29Execution]
  rw [dense_frame 512 "candidate_vto_copy_29" _ _ q offset outside]
#axiomsClean candidate29_frame_run

theorem candidate30_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate30.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate30Execution M initial).val := Option.some.inj (executed.symm.trans (candidate30Execution M initial).property)
  rw [same]
  simp only [candidate30Execution]
  rw [dense_frame 512 "candidate_vto_copy_30" _ _ q offset outside]
#axiomsClean candidate30_frame_run

theorem candidate31_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate31.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vto_copy_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate31Execution M initial).val := Option.some.inj (executed.symm.trans (candidate31Execution M initial).property)
  rw [same]
  simp only [candidate31Execution]
  rw [dense_frame 512 "candidate_vto_copy_31" _ _ q offset outside]
#axiomsClean candidate31_frame_run

theorem candidate32_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate32.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate32Execution M initial).val := Option.some.inj (executed.symm.trans (candidate32Execution M initial).property)
  rw [same]
  simp only [candidate32Execution]
  rw [dense_frame 512 "candidate_vmul" _ _ q offset outside]
#axiomsClean candidate32_frame_run

theorem candidate33_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate33.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate33Execution M initial).val := Option.some.inj (executed.symm.trans (candidate33Execution M initial).property)
  rw [same]
  simp only [candidate33Execution]
  rw [dense_frame 512 "candidate_vmul_1" _ _ q offset outside]
#axiomsClean candidate33_frame_run

theorem candidate34_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate34.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate34Execution M initial).val := Option.some.inj (executed.symm.trans (candidate34Execution M initial).property)
  rw [same]
  simp only [candidate34Execution]
  rw [dense_frame 512 "candidate_vmul_2" _ _ q offset outside]
#axiomsClean candidate34_frame_run

theorem candidate35_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate35.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate35Execution M initial).val := Option.some.inj (executed.symm.trans (candidate35Execution M initial).property)
  rw [same]
  simp only [candidate35Execution]
  rw [dense_frame 512 "candidate_vmul_3" _ _ q offset outside]
#axiomsClean candidate35_frame_run

theorem candidate36_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate36.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate36Execution M initial).val := Option.some.inj (executed.symm.trans (candidate36Execution M initial).property)
  rw [same]
  simp only [candidate36Execution]
  rw [dense_frame 512 "candidate_vmul_4" _ _ q offset outside]
#axiomsClean candidate36_frame_run

theorem candidate37_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate37.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate37Execution M initial).val := Option.some.inj (executed.symm.trans (candidate37Execution M initial).property)
  rw [same]
  simp only [candidate37Execution]
  rw [dense_frame 512 "candidate_vmul_5" _ _ q offset outside]
#axiomsClean candidate37_frame_run

theorem candidate38_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate38.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate38Execution M initial).val := Option.some.inj (executed.symm.trans (candidate38Execution M initial).property)
  rw [same]
  simp only [candidate38Execution]
  rw [dense_frame 512 "candidate_vmul_6" _ _ q offset outside]
#axiomsClean candidate38_frame_run

theorem candidate39_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate39.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate39Execution M initial).val := Option.some.inj (executed.symm.trans (candidate39Execution M initial).property)
  rw [same]
  simp only [candidate39Execution]
  rw [dense_frame 512 "candidate_vmul_7" _ _ q offset outside]
#axiomsClean candidate39_frame_run

theorem candidate40_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate40.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate40Execution M initial).val := Option.some.inj (executed.symm.trans (candidate40Execution M initial).property)
  rw [same]
  simp only [candidate40Execution]
  rw [dense_frame 512 "candidate_vmul_8" _ _ q offset outside]
#axiomsClean candidate40_frame_run

theorem candidate41_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate41.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate41Execution M initial).val := Option.some.inj (executed.symm.trans (candidate41Execution M initial).property)
  rw [same]
  simp only [candidate41Execution]
  rw [dense_frame 512 "candidate_vmul_9" _ _ q offset outside]
#axiomsClean candidate41_frame_run

theorem candidate42_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate42.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate42Execution M initial).val := Option.some.inj (executed.symm.trans (candidate42Execution M initial).property)
  rw [same]
  simp only [candidate42Execution]
  rw [dense_frame 512 "candidate_vmul_10" _ _ q offset outside]
#axiomsClean candidate42_frame_run

theorem candidate43_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate43.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate43Execution M initial).val := Option.some.inj (executed.symm.trans (candidate43Execution M initial).property)
  rw [same]
  simp only [candidate43Execution]
  rw [dense_frame 512 "candidate_vmul_11" _ _ q offset outside]
#axiomsClean candidate43_frame_run

theorem candidate44_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate44.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate44Execution M initial).val := Option.some.inj (executed.symm.trans (candidate44Execution M initial).property)
  rw [same]
  simp only [candidate44Execution]
  rw [dense_frame 512 "candidate_vmul_12" _ _ q offset outside]
#axiomsClean candidate44_frame_run

theorem candidate45_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate45.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate45Execution M initial).val := Option.some.inj (executed.symm.trans (candidate45Execution M initial).property)
  rw [same]
  simp only [candidate45Execution]
  rw [dense_frame 512 "candidate_vmul_13" _ _ q offset outside]
#axiomsClean candidate45_frame_run

theorem candidate46_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate46.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate46Execution M initial).val := Option.some.inj (executed.symm.trans (candidate46Execution M initial).property)
  rw [same]
  simp only [candidate46Execution]
  rw [dense_frame 512 "candidate_vmul_14" _ _ q offset outside]
#axiomsClean candidate46_frame_run

theorem candidate47_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate47.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate47Execution M initial).val := Option.some.inj (executed.symm.trans (candidate47Execution M initial).property)
  rw [same]
  simp only [candidate47Execution]
  rw [dense_frame 512 "candidate_vmul_15" _ _ q offset outside]
#axiomsClean candidate47_frame_run

theorem candidate48_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate48.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate48Execution M initial).val := Option.some.inj (executed.symm.trans (candidate48Execution M initial).property)
  rw [same]
  simp only [candidate48Execution]
  rw [dense_frame 512 "candidate_vmul_16" _ _ q offset outside]
#axiomsClean candidate48_frame_run

theorem candidate49_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate49.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate49Execution M initial).val := Option.some.inj (executed.symm.trans (candidate49Execution M initial).property)
  rw [same]
  simp only [candidate49Execution]
  rw [dense_frame 512 "candidate_vmul_17" _ _ q offset outside]
#axiomsClean candidate49_frame_run

theorem candidate50_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate50.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate50Execution M initial).val := Option.some.inj (executed.symm.trans (candidate50Execution M initial).property)
  rw [same]
  simp only [candidate50Execution]
  rw [dense_frame 512 "candidate_vmul_18" _ _ q offset outside]
#axiomsClean candidate50_frame_run

theorem candidate51_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate51.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate51Execution M initial).val := Option.some.inj (executed.symm.trans (candidate51Execution M initial).property)
  rw [same]
  simp only [candidate51Execution]
  rw [dense_frame 512 "candidate_vmul_19" _ _ q offset outside]
#axiomsClean candidate51_frame_run

theorem candidate52_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate52.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate52Execution M initial).val := Option.some.inj (executed.symm.trans (candidate52Execution M initial).property)
  rw [same]
  simp only [candidate52Execution]
  rw [dense_frame 512 "candidate_vmul_20" _ _ q offset outside]
#axiomsClean candidate52_frame_run

theorem candidate53_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate53.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate53Execution M initial).val := Option.some.inj (executed.symm.trans (candidate53Execution M initial).property)
  rw [same]
  simp only [candidate53Execution]
  rw [dense_frame 512 "candidate_vmul_21" _ _ q offset outside]
#axiomsClean candidate53_frame_run

theorem candidate54_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate54.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate54Execution M initial).val := Option.some.inj (executed.symm.trans (candidate54Execution M initial).property)
  rw [same]
  simp only [candidate54Execution]
  rw [dense_frame 512 "candidate_vmul_22" _ _ q offset outside]
#axiomsClean candidate54_frame_run

theorem candidate55_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate55.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate55Execution M initial).val := Option.some.inj (executed.symm.trans (candidate55Execution M initial).property)
  rw [same]
  simp only [candidate55Execution]
  rw [dense_frame 512 "candidate_vmul_23" _ _ q offset outside]
#axiomsClean candidate55_frame_run

theorem candidate56_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate56.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate56Execution M initial).val := Option.some.inj (executed.symm.trans (candidate56Execution M initial).property)
  rw [same]
  simp only [candidate56Execution]
  rw [dense_frame 512 "candidate_vmul_24" _ _ q offset outside]
#axiomsClean candidate56_frame_run

theorem candidate57_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate57.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate57Execution M initial).val := Option.some.inj (executed.symm.trans (candidate57Execution M initial).property)
  rw [same]
  simp only [candidate57Execution]
  rw [dense_frame 512 "candidate_vmul_25" _ _ q offset outside]
#axiomsClean candidate57_frame_run

theorem candidate58_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate58.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate58Execution M initial).val := Option.some.inj (executed.symm.trans (candidate58Execution M initial).property)
  rw [same]
  simp only [candidate58Execution]
  rw [dense_frame 512 "candidate_vmul_26" _ _ q offset outside]
#axiomsClean candidate58_frame_run

theorem candidate59_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate59.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate59Execution M initial).val := Option.some.inj (executed.symm.trans (candidate59Execution M initial).property)
  rw [same]
  simp only [candidate59Execution]
  rw [dense_frame 512 "candidate_vmul_27" _ _ q offset outside]
#axiomsClean candidate59_frame_run

theorem candidate60_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate60.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate60Execution M initial).val := Option.some.inj (executed.symm.trans (candidate60Execution M initial).property)
  rw [same]
  simp only [candidate60Execution]
  rw [dense_frame 512 "candidate_vmul_28" _ _ q offset outside]
#axiomsClean candidate60_frame_run

theorem candidate61_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate61.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate61Execution M initial).val := Option.some.inj (executed.symm.trans (candidate61Execution M initial).property)
  rw [same]
  simp only [candidate61Execution]
  rw [dense_frame 512 "candidate_vmul_29" _ _ q offset outside]
#axiomsClean candidate61_frame_run

theorem candidate62_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate62.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate62Execution M initial).val := Option.some.inj (executed.symm.trans (candidate62Execution M initial).property)
  rw [same]
  simp only [candidate62Execution]
  rw [dense_frame 512 "candidate_vmul_30" _ _ q offset outside]
#axiomsClean candidate62_frame_run

theorem candidate63_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate63.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vmul_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate63Execution M initial).val := Option.some.inj (executed.symm.trans (candidate63Execution M initial).property)
  rw [same]
  simp only [candidate63Execution]
  rw [dense_frame 512 "candidate_vmul_31" _ _ q offset outside]
#axiomsClean candidate63_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
