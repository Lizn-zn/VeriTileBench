import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages0
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original0_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original0.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original0Execution M initial).val := Option.some.inj (executed.symm.trans (original0Execution M initial).property)
  rw [same]
  simp only [original0Execution]
  rw [dense_frame 512 "vto_copy" _ _ q offset outside]
#axiomsClean original0_frame_run

theorem original1_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original1.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original1Execution M initial).val := Option.some.inj (executed.symm.trans (original1Execution M initial).property)
  rw [same]
  simp only [original1Execution]
  rw [dense_frame 512 "vmul" _ _ q offset outside]
#axiomsClean original1_frame_run

theorem original2_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original2.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original2Execution M initial).val := Option.some.inj (executed.symm.trans (original2Execution M initial).property)
  rw [same]
  simp only [original2Execution]
  rw [dense_frame 512 "vlerp" _ _ q offset outside]
#axiomsClean original2_frame_run

theorem original3_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original3.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original3Execution M initial).val := Option.some.inj (executed.symm.trans (original3Execution M initial).property)
  rw [same]
  simp only [original3Execution]
  rw [dense_frame 512 "vmul_1" _ _ q offset outside]
#axiomsClean original3_frame_run

theorem original4_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original4.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original4Execution M initial).val := Option.some.inj (executed.symm.trans (original4Execution M initial).property)
  rw [same]
  simp only [original4Execution]
  rw [dense_frame 512 "vaddcmul" _ _ q offset outside]
#axiomsClean original4_frame_run

theorem original5_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original5.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original5Execution M initial).val := Option.some.inj (executed.symm.trans (original5Execution M initial).property)
  rw [same]
  simp only [original5Execution]
  rw [dense_frame 512 "vsqrt" _ _ q offset outside]
#axiomsClean original5_frame_run

theorem original6_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original6.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original6Execution M initial).val := Option.some.inj (executed.symm.trans (original6Execution M initial).property)
  rw [same]
  simp only [original6Execution]
  rw [dense_frame 512 "vdiv" _ _ q offset outside]
#axiomsClean original6_frame_run

theorem original7_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original7.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original7Execution M initial).val := Option.some.inj (executed.symm.trans (original7Execution M initial).property)
  rw [same]
  simp only [original7Execution]
  rw [dense_frame 512 "vadd" _ _ q offset outside]
#axiomsClean original7_frame_run

theorem original8_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original8.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original8Execution M initial).val := Option.some.inj (executed.symm.trans (original8Execution M initial).property)
  rw [same]
  simp only [original8Execution]
  rw [dense_frame 512 "vaddcdiv" _ _ q offset outside]
#axiomsClean original8_frame_run

theorem original9_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original9.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original9Execution M initial).val := Option.some.inj (executed.symm.trans (original9Execution M initial).property)
  rw [same]
  simp only [original9Execution]
  rw [dense_frame 512 "vto_copy_1" _ _ q offset outside]
#axiomsClean original9_frame_run

theorem original10_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original10.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original10Execution M initial).val := Option.some.inj (executed.symm.trans (original10Execution M initial).property)
  rw [same]
  simp only [original10Execution]
  rw [dense_frame 512 "vmul_2" _ _ q offset outside]
#axiomsClean original10_frame_run

theorem original11_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original11.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original11Execution M initial).val := Option.some.inj (executed.symm.trans (original11Execution M initial).property)
  rw [same]
  simp only [original11Execution]
  rw [dense_frame 512 "vlerp_1" _ _ q offset outside]
#axiomsClean original11_frame_run

theorem original12_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original12.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original12Execution M initial).val := Option.some.inj (executed.symm.trans (original12Execution M initial).property)
  rw [same]
  simp only [original12Execution]
  rw [dense_frame 512 "vmul_3" _ _ q offset outside]
#axiomsClean original12_frame_run

theorem original13_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original13.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original13Execution M initial).val := Option.some.inj (executed.symm.trans (original13Execution M initial).property)
  rw [same]
  simp only [original13Execution]
  rw [dense_frame 512 "vaddcmul_1" _ _ q offset outside]
#axiomsClean original13_frame_run

theorem original14_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original14.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original14Execution M initial).val := Option.some.inj (executed.symm.trans (original14Execution M initial).property)
  rw [same]
  simp only [original14Execution]
  rw [dense_frame 512 "vsqrt_1" _ _ q offset outside]
#axiomsClean original14_frame_run

theorem original15_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original15.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original15Execution M initial).val := Option.some.inj (executed.symm.trans (original15Execution M initial).property)
  rw [same]
  simp only [original15Execution]
  rw [dense_frame 512 "vdiv_1" _ _ q offset outside]
#axiomsClean original15_frame_run

theorem original16_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original16.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original16Execution M initial).val := Option.some.inj (executed.symm.trans (original16Execution M initial).property)
  rw [same]
  simp only [original16Execution]
  rw [dense_frame 512 "vadd_1" _ _ q offset outside]
#axiomsClean original16_frame_run

theorem original17_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original17.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original17Execution M initial).val := Option.some.inj (executed.symm.trans (original17Execution M initial).property)
  rw [same]
  simp only [original17Execution]
  rw [dense_frame 512 "vaddcdiv_1" _ _ q offset outside]
#axiomsClean original17_frame_run

theorem original18_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original18.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original18Execution M initial).val := Option.some.inj (executed.symm.trans (original18Execution M initial).property)
  rw [same]
  simp only [original18Execution]
  rw [dense_frame 512 "vto_copy_2" _ _ q offset outside]
#axiomsClean original18_frame_run

theorem original19_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original19.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original19Execution M initial).val := Option.some.inj (executed.symm.trans (original19Execution M initial).property)
  rw [same]
  simp only [original19Execution]
  rw [dense_frame 512 "vmul_4" _ _ q offset outside]
#axiomsClean original19_frame_run

theorem original20_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original20.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original20Execution M initial).val := Option.some.inj (executed.symm.trans (original20Execution M initial).property)
  rw [same]
  simp only [original20Execution]
  rw [dense_frame 512 "vlerp_2" _ _ q offset outside]
#axiomsClean original20_frame_run

theorem original21_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original21.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original21Execution M initial).val := Option.some.inj (executed.symm.trans (original21Execution M initial).property)
  rw [same]
  simp only [original21Execution]
  rw [dense_frame 512 "vmul_5" _ _ q offset outside]
#axiomsClean original21_frame_run

theorem original22_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original22.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original22Execution M initial).val := Option.some.inj (executed.symm.trans (original22Execution M initial).property)
  rw [same]
  simp only [original22Execution]
  rw [dense_frame 512 "vaddcmul_2" _ _ q offset outside]
#axiomsClean original22_frame_run

theorem original23_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original23.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original23Execution M initial).val := Option.some.inj (executed.symm.trans (original23Execution M initial).property)
  rw [same]
  simp only [original23Execution]
  rw [dense_frame 512 "vsqrt_2" _ _ q offset outside]
#axiomsClean original23_frame_run

theorem original24_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original24.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original24Execution M initial).val := Option.some.inj (executed.symm.trans (original24Execution M initial).property)
  rw [same]
  simp only [original24Execution]
  rw [dense_frame 512 "vdiv_2" _ _ q offset outside]
#axiomsClean original24_frame_run

theorem original25_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original25.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original25Execution M initial).val := Option.some.inj (executed.symm.trans (original25Execution M initial).property)
  rw [same]
  simp only [original25Execution]
  rw [dense_frame 512 "vadd_2" _ _ q offset outside]
#axiomsClean original25_frame_run

theorem original26_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original26.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original26Execution M initial).val := Option.some.inj (executed.symm.trans (original26Execution M initial).property)
  rw [same]
  simp only [original26Execution]
  rw [dense_frame 512 "vaddcdiv_2" _ _ q offset outside]
#axiomsClean original26_frame_run

theorem original27_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original27.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original27Execution M initial).val := Option.some.inj (executed.symm.trans (original27Execution M initial).property)
  rw [same]
  simp only [original27Execution]
  rw [dense_frame 512 "vto_copy_3" _ _ q offset outside]
#axiomsClean original27_frame_run

theorem original28_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original28.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original28Execution M initial).val := Option.some.inj (executed.symm.trans (original28Execution M initial).property)
  rw [same]
  simp only [original28Execution]
  rw [dense_frame 512 "vmul_6" _ _ q offset outside]
#axiomsClean original28_frame_run

theorem original29_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original29.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original29Execution M initial).val := Option.some.inj (executed.symm.trans (original29Execution M initial).property)
  rw [same]
  simp only [original29Execution]
  rw [dense_frame 512 "vlerp_3" _ _ q offset outside]
#axiomsClean original29_frame_run

theorem original30_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original30.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original30Execution M initial).val := Option.some.inj (executed.symm.trans (original30Execution M initial).property)
  rw [same]
  simp only [original30Execution]
  rw [dense_frame 512 "vmul_7" _ _ q offset outside]
#axiomsClean original30_frame_run

theorem original31_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original31.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original31Execution M initial).val := Option.some.inj (executed.symm.trans (original31Execution M initial).property)
  rw [same]
  simp only [original31Execution]
  rw [dense_frame 512 "vaddcmul_3" _ _ q offset outside]
#axiomsClean original31_frame_run

theorem original32_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original32.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original32Execution M initial).val := Option.some.inj (executed.symm.trans (original32Execution M initial).property)
  rw [same]
  simp only [original32Execution]
  rw [dense_frame 512 "vsqrt_3" _ _ q offset outside]
#axiomsClean original32_frame_run

theorem original33_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original33.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original33Execution M initial).val := Option.some.inj (executed.symm.trans (original33Execution M initial).property)
  rw [same]
  simp only [original33Execution]
  rw [dense_frame 512 "vdiv_3" _ _ q offset outside]
#axiomsClean original33_frame_run

theorem original34_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original34.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original34Execution M initial).val := Option.some.inj (executed.symm.trans (original34Execution M initial).property)
  rw [same]
  simp only [original34Execution]
  rw [dense_frame 512 "vadd_3" _ _ q offset outside]
#axiomsClean original34_frame_run

theorem original35_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original35.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original35Execution M initial).val := Option.some.inj (executed.symm.trans (original35Execution M initial).property)
  rw [same]
  simp only [original35Execution]
  rw [dense_frame 512 "vaddcdiv_3" _ _ q offset outside]
#axiomsClean original35_frame_run

theorem original36_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original36.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original36Execution M initial).val := Option.some.inj (executed.symm.trans (original36Execution M initial).property)
  rw [same]
  simp only [original36Execution]
  rw [dense_frame 512 "vto_copy_4" _ _ q offset outside]
#axiomsClean original36_frame_run

theorem original37_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original37.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original37Execution M initial).val := Option.some.inj (executed.symm.trans (original37Execution M initial).property)
  rw [same]
  simp only [original37Execution]
  rw [dense_frame 512 "vmul_8" _ _ q offset outside]
#axiomsClean original37_frame_run

theorem original38_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original38.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original38Execution M initial).val := Option.some.inj (executed.symm.trans (original38Execution M initial).property)
  rw [same]
  simp only [original38Execution]
  rw [dense_frame 512 "vlerp_4" _ _ q offset outside]
#axiomsClean original38_frame_run

theorem original39_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original39.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original39Execution M initial).val := Option.some.inj (executed.symm.trans (original39Execution M initial).property)
  rw [same]
  simp only [original39Execution]
  rw [dense_frame 512 "vmul_9" _ _ q offset outside]
#axiomsClean original39_frame_run

theorem original40_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original40.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original40Execution M initial).val := Option.some.inj (executed.symm.trans (original40Execution M initial).property)
  rw [same]
  simp only [original40Execution]
  rw [dense_frame 512 "vaddcmul_4" _ _ q offset outside]
#axiomsClean original40_frame_run

theorem original41_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original41.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original41Execution M initial).val := Option.some.inj (executed.symm.trans (original41Execution M initial).property)
  rw [same]
  simp only [original41Execution]
  rw [dense_frame 512 "vsqrt_4" _ _ q offset outside]
#axiomsClean original41_frame_run

theorem original42_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original42.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original42Execution M initial).val := Option.some.inj (executed.symm.trans (original42Execution M initial).property)
  rw [same]
  simp only [original42Execution]
  rw [dense_frame 512 "vdiv_4" _ _ q offset outside]
#axiomsClean original42_frame_run

theorem original43_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original43.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original43Execution M initial).val := Option.some.inj (executed.symm.trans (original43Execution M initial).property)
  rw [same]
  simp only [original43Execution]
  rw [dense_frame 512 "vadd_4" _ _ q offset outside]
#axiomsClean original43_frame_run

theorem original44_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original44.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original44Execution M initial).val := Option.some.inj (executed.symm.trans (original44Execution M initial).property)
  rw [same]
  simp only [original44Execution]
  rw [dense_frame 512 "vaddcdiv_4" _ _ q offset outside]
#axiomsClean original44_frame_run

theorem original45_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original45.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original45Execution M initial).val := Option.some.inj (executed.symm.trans (original45Execution M initial).property)
  rw [same]
  simp only [original45Execution]
  rw [dense_frame 512 "vto_copy_5" _ _ q offset outside]
#axiomsClean original45_frame_run

theorem original46_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original46.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original46Execution M initial).val := Option.some.inj (executed.symm.trans (original46Execution M initial).property)
  rw [same]
  simp only [original46Execution]
  rw [dense_frame 512 "vmul_10" _ _ q offset outside]
#axiomsClean original46_frame_run

theorem original47_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original47.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original47Execution M initial).val := Option.some.inj (executed.symm.trans (original47Execution M initial).property)
  rw [same]
  simp only [original47Execution]
  rw [dense_frame 512 "vlerp_5" _ _ q offset outside]
#axiomsClean original47_frame_run

theorem original48_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original48.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original48Execution M initial).val := Option.some.inj (executed.symm.trans (original48Execution M initial).property)
  rw [same]
  simp only [original48Execution]
  rw [dense_frame 512 "vmul_11" _ _ q offset outside]
#axiomsClean original48_frame_run

theorem original49_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original49.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original49Execution M initial).val := Option.some.inj (executed.symm.trans (original49Execution M initial).property)
  rw [same]
  simp only [original49Execution]
  rw [dense_frame 512 "vaddcmul_5" _ _ q offset outside]
#axiomsClean original49_frame_run

theorem original50_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original50.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original50Execution M initial).val := Option.some.inj (executed.symm.trans (original50Execution M initial).property)
  rw [same]
  simp only [original50Execution]
  rw [dense_frame 512 "vsqrt_5" _ _ q offset outside]
#axiomsClean original50_frame_run

theorem original51_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original51.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original51Execution M initial).val := Option.some.inj (executed.symm.trans (original51Execution M initial).property)
  rw [same]
  simp only [original51Execution]
  rw [dense_frame 512 "vdiv_5" _ _ q offset outside]
#axiomsClean original51_frame_run

theorem original52_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original52.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original52Execution M initial).val := Option.some.inj (executed.symm.trans (original52Execution M initial).property)
  rw [same]
  simp only [original52Execution]
  rw [dense_frame 512 "vadd_5" _ _ q offset outside]
#axiomsClean original52_frame_run

theorem original53_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original53.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original53Execution M initial).val := Option.some.inj (executed.symm.trans (original53Execution M initial).property)
  rw [same]
  simp only [original53Execution]
  rw [dense_frame 512 "vaddcdiv_5" _ _ q offset outside]
#axiomsClean original53_frame_run

theorem original54_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original54.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original54Execution M initial).val := Option.some.inj (executed.symm.trans (original54Execution M initial).property)
  rw [same]
  simp only [original54Execution]
  rw [dense_frame 512 "vto_copy_6" _ _ q offset outside]
#axiomsClean original54_frame_run

theorem original55_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original55.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original55Execution M initial).val := Option.some.inj (executed.symm.trans (original55Execution M initial).property)
  rw [same]
  simp only [original55Execution]
  rw [dense_frame 512 "vmul_12" _ _ q offset outside]
#axiomsClean original55_frame_run

theorem original56_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original56.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original56Execution M initial).val := Option.some.inj (executed.symm.trans (original56Execution M initial).property)
  rw [same]
  simp only [original56Execution]
  rw [dense_frame 512 "vlerp_6" _ _ q offset outside]
#axiomsClean original56_frame_run

theorem original57_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original57.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original57Execution M initial).val := Option.some.inj (executed.symm.trans (original57Execution M initial).property)
  rw [same]
  simp only [original57Execution]
  rw [dense_frame 512 "vmul_13" _ _ q offset outside]
#axiomsClean original57_frame_run

theorem original58_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original58.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original58Execution M initial).val := Option.some.inj (executed.symm.trans (original58Execution M initial).property)
  rw [same]
  simp only [original58Execution]
  rw [dense_frame 512 "vaddcmul_6" _ _ q offset outside]
#axiomsClean original58_frame_run

theorem original59_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original59.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original59Execution M initial).val := Option.some.inj (executed.symm.trans (original59Execution M initial).property)
  rw [same]
  simp only [original59Execution]
  rw [dense_frame 512 "vsqrt_6" _ _ q offset outside]
#axiomsClean original59_frame_run

theorem original60_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original60.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original60Execution M initial).val := Option.some.inj (executed.symm.trans (original60Execution M initial).property)
  rw [same]
  simp only [original60Execution]
  rw [dense_frame 512 "vdiv_6" _ _ q offset outside]
#axiomsClean original60_frame_run

theorem original61_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original61.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original61Execution M initial).val := Option.some.inj (executed.symm.trans (original61Execution M initial).property)
  rw [same]
  simp only [original61Execution]
  rw [dense_frame 512 "vadd_6" _ _ q offset outside]
#axiomsClean original61_frame_run

theorem original62_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original62.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original62Execution M initial).val := Option.some.inj (executed.symm.trans (original62Execution M initial).property)
  rw [same]
  simp only [original62Execution]
  rw [dense_frame 512 "vaddcdiv_6" _ _ q offset outside]
#axiomsClean original62_frame_run

theorem original63_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original63.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original63Execution M initial).val := Option.some.inj (executed.symm.trans (original63Execution M initial).property)
  rw [same]
  simp only [original63Execution]
  rw [dense_frame 512 "vto_copy_7" _ _ q offset outside]
#axiomsClean original63_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
