import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages1
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original64_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original64.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original64Execution M initial).val := Option.some.inj (executed.symm.trans (original64Execution M initial).property)
  rw [same]
  simp only [original64Execution]
  rw [dense_frame 512 "vmul_14" _ _ q offset outside]
#axiomsClean original64_frame_run

theorem original65_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original65.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original65Execution M initial).val := Option.some.inj (executed.symm.trans (original65Execution M initial).property)
  rw [same]
  simp only [original65Execution]
  rw [dense_frame 512 "vlerp_7" _ _ q offset outside]
#axiomsClean original65_frame_run

theorem original66_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original66.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original66Execution M initial).val := Option.some.inj (executed.symm.trans (original66Execution M initial).property)
  rw [same]
  simp only [original66Execution]
  rw [dense_frame 512 "vmul_15" _ _ q offset outside]
#axiomsClean original66_frame_run

theorem original67_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original67.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original67Execution M initial).val := Option.some.inj (executed.symm.trans (original67Execution M initial).property)
  rw [same]
  simp only [original67Execution]
  rw [dense_frame 512 "vaddcmul_7" _ _ q offset outside]
#axiomsClean original67_frame_run

theorem original68_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original68.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original68Execution M initial).val := Option.some.inj (executed.symm.trans (original68Execution M initial).property)
  rw [same]
  simp only [original68Execution]
  rw [dense_frame 512 "vsqrt_7" _ _ q offset outside]
#axiomsClean original68_frame_run

theorem original69_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original69.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original69Execution M initial).val := Option.some.inj (executed.symm.trans (original69Execution M initial).property)
  rw [same]
  simp only [original69Execution]
  rw [dense_frame 512 "vdiv_7" _ _ q offset outside]
#axiomsClean original69_frame_run

theorem original70_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original70.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original70Execution M initial).val := Option.some.inj (executed.symm.trans (original70Execution M initial).property)
  rw [same]
  simp only [original70Execution]
  rw [dense_frame 512 "vadd_7" _ _ q offset outside]
#axiomsClean original70_frame_run

theorem original71_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original71.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original71Execution M initial).val := Option.some.inj (executed.symm.trans (original71Execution M initial).property)
  rw [same]
  simp only [original71Execution]
  rw [dense_frame 512 "vaddcdiv_7" _ _ q offset outside]
#axiomsClean original71_frame_run

theorem original72_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original72.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original72Execution M initial).val := Option.some.inj (executed.symm.trans (original72Execution M initial).property)
  rw [same]
  simp only [original72Execution]
  rw [dense_frame 512 "vto_copy_8" _ _ q offset outside]
#axiomsClean original72_frame_run

theorem original73_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original73.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original73Execution M initial).val := Option.some.inj (executed.symm.trans (original73Execution M initial).property)
  rw [same]
  simp only [original73Execution]
  rw [dense_frame 512 "vmul_16" _ _ q offset outside]
#axiomsClean original73_frame_run

theorem original74_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original74.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original74Execution M initial).val := Option.some.inj (executed.symm.trans (original74Execution M initial).property)
  rw [same]
  simp only [original74Execution]
  rw [dense_frame 512 "vlerp_8" _ _ q offset outside]
#axiomsClean original74_frame_run

theorem original75_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original75.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original75Execution M initial).val := Option.some.inj (executed.symm.trans (original75Execution M initial).property)
  rw [same]
  simp only [original75Execution]
  rw [dense_frame 512 "vmul_17" _ _ q offset outside]
#axiomsClean original75_frame_run

theorem original76_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original76.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original76Execution M initial).val := Option.some.inj (executed.symm.trans (original76Execution M initial).property)
  rw [same]
  simp only [original76Execution]
  rw [dense_frame 512 "vaddcmul_8" _ _ q offset outside]
#axiomsClean original76_frame_run

theorem original77_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original77.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original77Execution M initial).val := Option.some.inj (executed.symm.trans (original77Execution M initial).property)
  rw [same]
  simp only [original77Execution]
  rw [dense_frame 512 "vsqrt_8" _ _ q offset outside]
#axiomsClean original77_frame_run

theorem original78_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original78.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original78Execution M initial).val := Option.some.inj (executed.symm.trans (original78Execution M initial).property)
  rw [same]
  simp only [original78Execution]
  rw [dense_frame 512 "vdiv_8" _ _ q offset outside]
#axiomsClean original78_frame_run

theorem original79_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original79.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original79Execution M initial).val := Option.some.inj (executed.symm.trans (original79Execution M initial).property)
  rw [same]
  simp only [original79Execution]
  rw [dense_frame 512 "vadd_8" _ _ q offset outside]
#axiomsClean original79_frame_run

theorem original80_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original80.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original80Execution M initial).val := Option.some.inj (executed.symm.trans (original80Execution M initial).property)
  rw [same]
  simp only [original80Execution]
  rw [dense_frame 512 "vaddcdiv_8" _ _ q offset outside]
#axiomsClean original80_frame_run

theorem original81_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original81.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original81Execution M initial).val := Option.some.inj (executed.symm.trans (original81Execution M initial).property)
  rw [same]
  simp only [original81Execution]
  rw [dense_frame 512 "vto_copy_9" _ _ q offset outside]
#axiomsClean original81_frame_run

theorem original82_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original82.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original82Execution M initial).val := Option.some.inj (executed.symm.trans (original82Execution M initial).property)
  rw [same]
  simp only [original82Execution]
  rw [dense_frame 512 "vmul_18" _ _ q offset outside]
#axiomsClean original82_frame_run

theorem original83_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original83.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original83Execution M initial).val := Option.some.inj (executed.symm.trans (original83Execution M initial).property)
  rw [same]
  simp only [original83Execution]
  rw [dense_frame 512 "vlerp_9" _ _ q offset outside]
#axiomsClean original83_frame_run

theorem original84_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original84.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original84Execution M initial).val := Option.some.inj (executed.symm.trans (original84Execution M initial).property)
  rw [same]
  simp only [original84Execution]
  rw [dense_frame 512 "vmul_19" _ _ q offset outside]
#axiomsClean original84_frame_run

theorem original85_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original85.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original85Execution M initial).val := Option.some.inj (executed.symm.trans (original85Execution M initial).property)
  rw [same]
  simp only [original85Execution]
  rw [dense_frame 512 "vaddcmul_9" _ _ q offset outside]
#axiomsClean original85_frame_run

theorem original86_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original86.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original86Execution M initial).val := Option.some.inj (executed.symm.trans (original86Execution M initial).property)
  rw [same]
  simp only [original86Execution]
  rw [dense_frame 512 "vsqrt_9" _ _ q offset outside]
#axiomsClean original86_frame_run

theorem original87_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original87.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original87Execution M initial).val := Option.some.inj (executed.symm.trans (original87Execution M initial).property)
  rw [same]
  simp only [original87Execution]
  rw [dense_frame 512 "vdiv_9" _ _ q offset outside]
#axiomsClean original87_frame_run

theorem original88_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original88.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original88Execution M initial).val := Option.some.inj (executed.symm.trans (original88Execution M initial).property)
  rw [same]
  simp only [original88Execution]
  rw [dense_frame 512 "vadd_9" _ _ q offset outside]
#axiomsClean original88_frame_run

theorem original89_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original89.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original89Execution M initial).val := Option.some.inj (executed.symm.trans (original89Execution M initial).property)
  rw [same]
  simp only [original89Execution]
  rw [dense_frame 512 "vaddcdiv_9" _ _ q offset outside]
#axiomsClean original89_frame_run

theorem original90_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original90.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original90Execution M initial).val := Option.some.inj (executed.symm.trans (original90Execution M initial).property)
  rw [same]
  simp only [original90Execution]
  rw [dense_frame 512 "vto_copy_10" _ _ q offset outside]
#axiomsClean original90_frame_run

theorem original91_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original91.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original91Execution M initial).val := Option.some.inj (executed.symm.trans (original91Execution M initial).property)
  rw [same]
  simp only [original91Execution]
  rw [dense_frame 512 "vmul_20" _ _ q offset outside]
#axiomsClean original91_frame_run

theorem original92_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original92.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original92Execution M initial).val := Option.some.inj (executed.symm.trans (original92Execution M initial).property)
  rw [same]
  simp only [original92Execution]
  rw [dense_frame 512 "vlerp_10" _ _ q offset outside]
#axiomsClean original92_frame_run

theorem original93_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original93.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original93Execution M initial).val := Option.some.inj (executed.symm.trans (original93Execution M initial).property)
  rw [same]
  simp only [original93Execution]
  rw [dense_frame 512 "vmul_21" _ _ q offset outside]
#axiomsClean original93_frame_run

theorem original94_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original94.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original94Execution M initial).val := Option.some.inj (executed.symm.trans (original94Execution M initial).property)
  rw [same]
  simp only [original94Execution]
  rw [dense_frame 512 "vaddcmul_10" _ _ q offset outside]
#axiomsClean original94_frame_run

theorem original95_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original95.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original95Execution M initial).val := Option.some.inj (executed.symm.trans (original95Execution M initial).property)
  rw [same]
  simp only [original95Execution]
  rw [dense_frame 512 "vsqrt_10" _ _ q offset outside]
#axiomsClean original95_frame_run

theorem original96_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original96.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original96Execution M initial).val := Option.some.inj (executed.symm.trans (original96Execution M initial).property)
  rw [same]
  simp only [original96Execution]
  rw [dense_frame 512 "vdiv_10" _ _ q offset outside]
#axiomsClean original96_frame_run

theorem original97_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original97.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original97Execution M initial).val := Option.some.inj (executed.symm.trans (original97Execution M initial).property)
  rw [same]
  simp only [original97Execution]
  rw [dense_frame 512 "vadd_10" _ _ q offset outside]
#axiomsClean original97_frame_run

theorem original98_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original98.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original98Execution M initial).val := Option.some.inj (executed.symm.trans (original98Execution M initial).property)
  rw [same]
  simp only [original98Execution]
  rw [dense_frame 512 "vaddcdiv_10" _ _ q offset outside]
#axiomsClean original98_frame_run

theorem original99_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original99.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original99Execution M initial).val := Option.some.inj (executed.symm.trans (original99Execution M initial).property)
  rw [same]
  simp only [original99Execution]
  rw [dense_frame 512 "vto_copy_11" _ _ q offset outside]
#axiomsClean original99_frame_run

theorem original100_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original100.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original100Execution M initial).val := Option.some.inj (executed.symm.trans (original100Execution M initial).property)
  rw [same]
  simp only [original100Execution]
  rw [dense_frame 512 "vmul_22" _ _ q offset outside]
#axiomsClean original100_frame_run

theorem original101_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original101.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original101Execution M initial).val := Option.some.inj (executed.symm.trans (original101Execution M initial).property)
  rw [same]
  simp only [original101Execution]
  rw [dense_frame 512 "vlerp_11" _ _ q offset outside]
#axiomsClean original101_frame_run

theorem original102_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original102.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original102Execution M initial).val := Option.some.inj (executed.symm.trans (original102Execution M initial).property)
  rw [same]
  simp only [original102Execution]
  rw [dense_frame 512 "vmul_23" _ _ q offset outside]
#axiomsClean original102_frame_run

theorem original103_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original103.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original103Execution M initial).val := Option.some.inj (executed.symm.trans (original103Execution M initial).property)
  rw [same]
  simp only [original103Execution]
  rw [dense_frame 512 "vaddcmul_11" _ _ q offset outside]
#axiomsClean original103_frame_run

theorem original104_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original104.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original104Execution M initial).val := Option.some.inj (executed.symm.trans (original104Execution M initial).property)
  rw [same]
  simp only [original104Execution]
  rw [dense_frame 512 "vsqrt_11" _ _ q offset outside]
#axiomsClean original104_frame_run

theorem original105_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original105.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original105Execution M initial).val := Option.some.inj (executed.symm.trans (original105Execution M initial).property)
  rw [same]
  simp only [original105Execution]
  rw [dense_frame 512 "vdiv_11" _ _ q offset outside]
#axiomsClean original105_frame_run

theorem original106_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original106.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original106Execution M initial).val := Option.some.inj (executed.symm.trans (original106Execution M initial).property)
  rw [same]
  simp only [original106Execution]
  rw [dense_frame 512 "vadd_11" _ _ q offset outside]
#axiomsClean original106_frame_run

theorem original107_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original107.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original107Execution M initial).val := Option.some.inj (executed.symm.trans (original107Execution M initial).property)
  rw [same]
  simp only [original107Execution]
  rw [dense_frame 512 "vaddcdiv_11" _ _ q offset outside]
#axiomsClean original107_frame_run

theorem original108_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original108.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original108Execution M initial).val := Option.some.inj (executed.symm.trans (original108Execution M initial).property)
  rw [same]
  simp only [original108Execution]
  rw [dense_frame 512 "vto_copy_12" _ _ q offset outside]
#axiomsClean original108_frame_run

theorem original109_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original109.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original109Execution M initial).val := Option.some.inj (executed.symm.trans (original109Execution M initial).property)
  rw [same]
  simp only [original109Execution]
  rw [dense_frame 512 "vmul_24" _ _ q offset outside]
#axiomsClean original109_frame_run

theorem original110_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original110.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original110Execution M initial).val := Option.some.inj (executed.symm.trans (original110Execution M initial).property)
  rw [same]
  simp only [original110Execution]
  rw [dense_frame 512 "vlerp_12" _ _ q offset outside]
#axiomsClean original110_frame_run

theorem original111_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original111.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original111Execution M initial).val := Option.some.inj (executed.symm.trans (original111Execution M initial).property)
  rw [same]
  simp only [original111Execution]
  rw [dense_frame 512 "vmul_25" _ _ q offset outside]
#axiomsClean original111_frame_run

theorem original112_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original112.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original112Execution M initial).val := Option.some.inj (executed.symm.trans (original112Execution M initial).property)
  rw [same]
  simp only [original112Execution]
  rw [dense_frame 512 "vaddcmul_12" _ _ q offset outside]
#axiomsClean original112_frame_run

theorem original113_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original113.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original113Execution M initial).val := Option.some.inj (executed.symm.trans (original113Execution M initial).property)
  rw [same]
  simp only [original113Execution]
  rw [dense_frame 512 "vsqrt_12" _ _ q offset outside]
#axiomsClean original113_frame_run

theorem original114_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original114.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original114Execution M initial).val := Option.some.inj (executed.symm.trans (original114Execution M initial).property)
  rw [same]
  simp only [original114Execution]
  rw [dense_frame 512 "vdiv_12" _ _ q offset outside]
#axiomsClean original114_frame_run

theorem original115_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original115.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original115Execution M initial).val := Option.some.inj (executed.symm.trans (original115Execution M initial).property)
  rw [same]
  simp only [original115Execution]
  rw [dense_frame 512 "vadd_12" _ _ q offset outside]
#axiomsClean original115_frame_run

theorem original116_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original116.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original116Execution M initial).val := Option.some.inj (executed.symm.trans (original116Execution M initial).property)
  rw [same]
  simp only [original116Execution]
  rw [dense_frame 512 "vaddcdiv_12" _ _ q offset outside]
#axiomsClean original116_frame_run

theorem original117_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original117.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original117Execution M initial).val := Option.some.inj (executed.symm.trans (original117Execution M initial).property)
  rw [same]
  simp only [original117Execution]
  rw [dense_frame 512 "vto_copy_13" _ _ q offset outside]
#axiomsClean original117_frame_run

theorem original118_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original118.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original118Execution M initial).val := Option.some.inj (executed.symm.trans (original118Execution M initial).property)
  rw [same]
  simp only [original118Execution]
  rw [dense_frame 512 "vmul_26" _ _ q offset outside]
#axiomsClean original118_frame_run

theorem original119_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original119.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original119Execution M initial).val := Option.some.inj (executed.symm.trans (original119Execution M initial).property)
  rw [same]
  simp only [original119Execution]
  rw [dense_frame 512 "vlerp_13" _ _ q offset outside]
#axiomsClean original119_frame_run

theorem original120_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original120.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original120Execution M initial).val := Option.some.inj (executed.symm.trans (original120Execution M initial).property)
  rw [same]
  simp only [original120Execution]
  rw [dense_frame 512 "vmul_27" _ _ q offset outside]
#axiomsClean original120_frame_run

theorem original121_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original121.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original121Execution M initial).val := Option.some.inj (executed.symm.trans (original121Execution M initial).property)
  rw [same]
  simp only [original121Execution]
  rw [dense_frame 512 "vaddcmul_13" _ _ q offset outside]
#axiomsClean original121_frame_run

theorem original122_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original122.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original122Execution M initial).val := Option.some.inj (executed.symm.trans (original122Execution M initial).property)
  rw [same]
  simp only [original122Execution]
  rw [dense_frame 512 "vsqrt_13" _ _ q offset outside]
#axiomsClean original122_frame_run

theorem original123_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original123.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original123Execution M initial).val := Option.some.inj (executed.symm.trans (original123Execution M initial).property)
  rw [same]
  simp only [original123Execution]
  rw [dense_frame 512 "vdiv_13" _ _ q offset outside]
#axiomsClean original123_frame_run

theorem original124_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original124.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original124Execution M initial).val := Option.some.inj (executed.symm.trans (original124Execution M initial).property)
  rw [same]
  simp only [original124Execution]
  rw [dense_frame 512 "vadd_13" _ _ q offset outside]
#axiomsClean original124_frame_run

theorem original125_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original125.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original125Execution M initial).val := Option.some.inj (executed.symm.trans (original125Execution M initial).property)
  rw [same]
  simp only [original125Execution]
  rw [dense_frame 512 "vaddcdiv_13" _ _ q offset outside]
#axiomsClean original125_frame_run

theorem original126_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original126.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original126Execution M initial).val := Option.some.inj (executed.symm.trans (original126Execution M initial).property)
  rw [same]
  simp only [original126Execution]
  rw [dense_frame 512 "vto_copy_14" _ _ q offset outside]
#axiomsClean original126_frame_run

theorem original127_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original127.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original127Execution M initial).val := Option.some.inj (executed.symm.trans (original127Execution M initial).property)
  rw [same]
  simp only [original127Execution]
  rw [dense_frame 512 "vmul_28" _ _ q offset outside]
#axiomsClean original127_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
