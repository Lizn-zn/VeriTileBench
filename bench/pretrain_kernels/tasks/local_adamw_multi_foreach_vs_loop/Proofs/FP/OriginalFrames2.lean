import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages2
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original128_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original128.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original128Execution M initial).val := Option.some.inj (executed.symm.trans (original128Execution M initial).property)
  rw [same]
  simp only [original128Execution]
  rw [dense_frame 512 "vlerp_14" _ _ q offset outside]
#axiomsClean original128_frame_run

theorem original129_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original129.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original129Execution M initial).val := Option.some.inj (executed.symm.trans (original129Execution M initial).property)
  rw [same]
  simp only [original129Execution]
  rw [dense_frame 512 "vmul_29" _ _ q offset outside]
#axiomsClean original129_frame_run

theorem original130_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original130.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original130Execution M initial).val := Option.some.inj (executed.symm.trans (original130Execution M initial).property)
  rw [same]
  simp only [original130Execution]
  rw [dense_frame 512 "vaddcmul_14" _ _ q offset outside]
#axiomsClean original130_frame_run

theorem original131_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original131.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original131Execution M initial).val := Option.some.inj (executed.symm.trans (original131Execution M initial).property)
  rw [same]
  simp only [original131Execution]
  rw [dense_frame 512 "vsqrt_14" _ _ q offset outside]
#axiomsClean original131_frame_run

theorem original132_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original132.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original132Execution M initial).val := Option.some.inj (executed.symm.trans (original132Execution M initial).property)
  rw [same]
  simp only [original132Execution]
  rw [dense_frame 512 "vdiv_14" _ _ q offset outside]
#axiomsClean original132_frame_run

theorem original133_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original133.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original133Execution M initial).val := Option.some.inj (executed.symm.trans (original133Execution M initial).property)
  rw [same]
  simp only [original133Execution]
  rw [dense_frame 512 "vadd_14" _ _ q offset outside]
#axiomsClean original133_frame_run

theorem original134_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original134.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original134Execution M initial).val := Option.some.inj (executed.symm.trans (original134Execution M initial).property)
  rw [same]
  simp only [original134Execution]
  rw [dense_frame 512 "vaddcdiv_14" _ _ q offset outside]
#axiomsClean original134_frame_run

theorem original135_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original135.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original135Execution M initial).val := Option.some.inj (executed.symm.trans (original135Execution M initial).property)
  rw [same]
  simp only [original135Execution]
  rw [dense_frame 512 "vto_copy_15" _ _ q offset outside]
#axiomsClean original135_frame_run

theorem original136_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original136.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original136Execution M initial).val := Option.some.inj (executed.symm.trans (original136Execution M initial).property)
  rw [same]
  simp only [original136Execution]
  rw [dense_frame 512 "vmul_30" _ _ q offset outside]
#axiomsClean original136_frame_run

theorem original137_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original137.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original137Execution M initial).val := Option.some.inj (executed.symm.trans (original137Execution M initial).property)
  rw [same]
  simp only [original137Execution]
  rw [dense_frame 512 "vlerp_15" _ _ q offset outside]
#axiomsClean original137_frame_run

theorem original138_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original138.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original138Execution M initial).val := Option.some.inj (executed.symm.trans (original138Execution M initial).property)
  rw [same]
  simp only [original138Execution]
  rw [dense_frame 512 "vmul_31" _ _ q offset outside]
#axiomsClean original138_frame_run

theorem original139_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original139.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original139Execution M initial).val := Option.some.inj (executed.symm.trans (original139Execution M initial).property)
  rw [same]
  simp only [original139Execution]
  rw [dense_frame 512 "vaddcmul_15" _ _ q offset outside]
#axiomsClean original139_frame_run

theorem original140_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original140.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original140Execution M initial).val := Option.some.inj (executed.symm.trans (original140Execution M initial).property)
  rw [same]
  simp only [original140Execution]
  rw [dense_frame 512 "vsqrt_15" _ _ q offset outside]
#axiomsClean original140_frame_run

theorem original141_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original141.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original141Execution M initial).val := Option.some.inj (executed.symm.trans (original141Execution M initial).property)
  rw [same]
  simp only [original141Execution]
  rw [dense_frame 512 "vdiv_15" _ _ q offset outside]
#axiomsClean original141_frame_run

theorem original142_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original142.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original142Execution M initial).val := Option.some.inj (executed.symm.trans (original142Execution M initial).property)
  rw [same]
  simp only [original142Execution]
  rw [dense_frame 512 "vadd_15" _ _ q offset outside]
#axiomsClean original142_frame_run

theorem original143_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original143.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original143Execution M initial).val := Option.some.inj (executed.symm.trans (original143Execution M initial).property)
  rw [same]
  simp only [original143Execution]
  rw [dense_frame 512 "vaddcdiv_15" _ _ q offset outside]
#axiomsClean original143_frame_run

theorem original144_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original144.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original144Execution M initial).val := Option.some.inj (executed.symm.trans (original144Execution M initial).property)
  rw [same]
  simp only [original144Execution]
  rw [dense_frame 512 "vto_copy_16" _ _ q offset outside]
#axiomsClean original144_frame_run

theorem original145_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original145.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_32" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original145Execution M initial).val := Option.some.inj (executed.symm.trans (original145Execution M initial).property)
  rw [same]
  simp only [original145Execution]
  rw [dense_frame 512 "vmul_32" _ _ q offset outside]
#axiomsClean original145_frame_run

theorem original146_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original146.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original146Execution M initial).val := Option.some.inj (executed.symm.trans (original146Execution M initial).property)
  rw [same]
  simp only [original146Execution]
  rw [dense_frame 512 "vlerp_16" _ _ q offset outside]
#axiomsClean original146_frame_run

theorem original147_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original147.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_33" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original147Execution M initial).val := Option.some.inj (executed.symm.trans (original147Execution M initial).property)
  rw [same]
  simp only [original147Execution]
  rw [dense_frame 512 "vmul_33" _ _ q offset outside]
#axiomsClean original147_frame_run

theorem original148_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original148.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original148Execution M initial).val := Option.some.inj (executed.symm.trans (original148Execution M initial).property)
  rw [same]
  simp only [original148Execution]
  rw [dense_frame 512 "vaddcmul_16" _ _ q offset outside]
#axiomsClean original148_frame_run

theorem original149_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original149.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original149Execution M initial).val := Option.some.inj (executed.symm.trans (original149Execution M initial).property)
  rw [same]
  simp only [original149Execution]
  rw [dense_frame 512 "vsqrt_16" _ _ q offset outside]
#axiomsClean original149_frame_run

theorem original150_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original150.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original150Execution M initial).val := Option.some.inj (executed.symm.trans (original150Execution M initial).property)
  rw [same]
  simp only [original150Execution]
  rw [dense_frame 512 "vdiv_16" _ _ q offset outside]
#axiomsClean original150_frame_run

theorem original151_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original151.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original151Execution M initial).val := Option.some.inj (executed.symm.trans (original151Execution M initial).property)
  rw [same]
  simp only [original151Execution]
  rw [dense_frame 512 "vadd_16" _ _ q offset outside]
#axiomsClean original151_frame_run

theorem original152_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original152.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original152Execution M initial).val := Option.some.inj (executed.symm.trans (original152Execution M initial).property)
  rw [same]
  simp only [original152Execution]
  rw [dense_frame 512 "vaddcdiv_16" _ _ q offset outside]
#axiomsClean original152_frame_run

theorem original153_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original153.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original153Execution M initial).val := Option.some.inj (executed.symm.trans (original153Execution M initial).property)
  rw [same]
  simp only [original153Execution]
  rw [dense_frame 512 "vto_copy_17" _ _ q offset outside]
#axiomsClean original153_frame_run

theorem original154_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original154.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_34" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original154Execution M initial).val := Option.some.inj (executed.symm.trans (original154Execution M initial).property)
  rw [same]
  simp only [original154Execution]
  rw [dense_frame 512 "vmul_34" _ _ q offset outside]
#axiomsClean original154_frame_run

theorem original155_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original155.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original155Execution M initial).val := Option.some.inj (executed.symm.trans (original155Execution M initial).property)
  rw [same]
  simp only [original155Execution]
  rw [dense_frame 512 "vlerp_17" _ _ q offset outside]
#axiomsClean original155_frame_run

theorem original156_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original156.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_35" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original156Execution M initial).val := Option.some.inj (executed.symm.trans (original156Execution M initial).property)
  rw [same]
  simp only [original156Execution]
  rw [dense_frame 512 "vmul_35" _ _ q offset outside]
#axiomsClean original156_frame_run

theorem original157_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original157.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original157Execution M initial).val := Option.some.inj (executed.symm.trans (original157Execution M initial).property)
  rw [same]
  simp only [original157Execution]
  rw [dense_frame 512 "vaddcmul_17" _ _ q offset outside]
#axiomsClean original157_frame_run

theorem original158_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original158.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original158Execution M initial).val := Option.some.inj (executed.symm.trans (original158Execution M initial).property)
  rw [same]
  simp only [original158Execution]
  rw [dense_frame 512 "vsqrt_17" _ _ q offset outside]
#axiomsClean original158_frame_run

theorem original159_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original159.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original159Execution M initial).val := Option.some.inj (executed.symm.trans (original159Execution M initial).property)
  rw [same]
  simp only [original159Execution]
  rw [dense_frame 512 "vdiv_17" _ _ q offset outside]
#axiomsClean original159_frame_run

theorem original160_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original160.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original160Execution M initial).val := Option.some.inj (executed.symm.trans (original160Execution M initial).property)
  rw [same]
  simp only [original160Execution]
  rw [dense_frame 512 "vadd_17" _ _ q offset outside]
#axiomsClean original160_frame_run

theorem original161_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original161.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original161Execution M initial).val := Option.some.inj (executed.symm.trans (original161Execution M initial).property)
  rw [same]
  simp only [original161Execution]
  rw [dense_frame 512 "vaddcdiv_17" _ _ q offset outside]
#axiomsClean original161_frame_run

theorem original162_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original162.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original162Execution M initial).val := Option.some.inj (executed.symm.trans (original162Execution M initial).property)
  rw [same]
  simp only [original162Execution]
  rw [dense_frame 512 "vto_copy_18" _ _ q offset outside]
#axiomsClean original162_frame_run

theorem original163_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original163.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_36" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original163Execution M initial).val := Option.some.inj (executed.symm.trans (original163Execution M initial).property)
  rw [same]
  simp only [original163Execution]
  rw [dense_frame 512 "vmul_36" _ _ q offset outside]
#axiomsClean original163_frame_run

theorem original164_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original164.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original164Execution M initial).val := Option.some.inj (executed.symm.trans (original164Execution M initial).property)
  rw [same]
  simp only [original164Execution]
  rw [dense_frame 512 "vlerp_18" _ _ q offset outside]
#axiomsClean original164_frame_run

theorem original165_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original165.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_37" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original165Execution M initial).val := Option.some.inj (executed.symm.trans (original165Execution M initial).property)
  rw [same]
  simp only [original165Execution]
  rw [dense_frame 512 "vmul_37" _ _ q offset outside]
#axiomsClean original165_frame_run

theorem original166_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original166.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original166Execution M initial).val := Option.some.inj (executed.symm.trans (original166Execution M initial).property)
  rw [same]
  simp only [original166Execution]
  rw [dense_frame 512 "vaddcmul_18" _ _ q offset outside]
#axiomsClean original166_frame_run

theorem original167_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original167.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original167Execution M initial).val := Option.some.inj (executed.symm.trans (original167Execution M initial).property)
  rw [same]
  simp only [original167Execution]
  rw [dense_frame 512 "vsqrt_18" _ _ q offset outside]
#axiomsClean original167_frame_run

theorem original168_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original168.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original168Execution M initial).val := Option.some.inj (executed.symm.trans (original168Execution M initial).property)
  rw [same]
  simp only [original168Execution]
  rw [dense_frame 512 "vdiv_18" _ _ q offset outside]
#axiomsClean original168_frame_run

theorem original169_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original169.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original169Execution M initial).val := Option.some.inj (executed.symm.trans (original169Execution M initial).property)
  rw [same]
  simp only [original169Execution]
  rw [dense_frame 512 "vadd_18" _ _ q offset outside]
#axiomsClean original169_frame_run

theorem original170_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original170.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original170Execution M initial).val := Option.some.inj (executed.symm.trans (original170Execution M initial).property)
  rw [same]
  simp only [original170Execution]
  rw [dense_frame 512 "vaddcdiv_18" _ _ q offset outside]
#axiomsClean original170_frame_run

theorem original171_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original171.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original171Execution M initial).val := Option.some.inj (executed.symm.trans (original171Execution M initial).property)
  rw [same]
  simp only [original171Execution]
  rw [dense_frame 512 "vto_copy_19" _ _ q offset outside]
#axiomsClean original171_frame_run

theorem original172_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original172.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_38" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original172Execution M initial).val := Option.some.inj (executed.symm.trans (original172Execution M initial).property)
  rw [same]
  simp only [original172Execution]
  rw [dense_frame 512 "vmul_38" _ _ q offset outside]
#axiomsClean original172_frame_run

theorem original173_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original173.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original173Execution M initial).val := Option.some.inj (executed.symm.trans (original173Execution M initial).property)
  rw [same]
  simp only [original173Execution]
  rw [dense_frame 512 "vlerp_19" _ _ q offset outside]
#axiomsClean original173_frame_run

theorem original174_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original174.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_39" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original174Execution M initial).val := Option.some.inj (executed.symm.trans (original174Execution M initial).property)
  rw [same]
  simp only [original174Execution]
  rw [dense_frame 512 "vmul_39" _ _ q offset outside]
#axiomsClean original174_frame_run

theorem original175_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original175.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original175Execution M initial).val := Option.some.inj (executed.symm.trans (original175Execution M initial).property)
  rw [same]
  simp only [original175Execution]
  rw [dense_frame 512 "vaddcmul_19" _ _ q offset outside]
#axiomsClean original175_frame_run

theorem original176_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original176.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original176Execution M initial).val := Option.some.inj (executed.symm.trans (original176Execution M initial).property)
  rw [same]
  simp only [original176Execution]
  rw [dense_frame 512 "vsqrt_19" _ _ q offset outside]
#axiomsClean original176_frame_run

theorem original177_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original177.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original177Execution M initial).val := Option.some.inj (executed.symm.trans (original177Execution M initial).property)
  rw [same]
  simp only [original177Execution]
  rw [dense_frame 512 "vdiv_19" _ _ q offset outside]
#axiomsClean original177_frame_run

theorem original178_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original178.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original178Execution M initial).val := Option.some.inj (executed.symm.trans (original178Execution M initial).property)
  rw [same]
  simp only [original178Execution]
  rw [dense_frame 512 "vadd_19" _ _ q offset outside]
#axiomsClean original178_frame_run

theorem original179_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original179.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original179Execution M initial).val := Option.some.inj (executed.symm.trans (original179Execution M initial).property)
  rw [same]
  simp only [original179Execution]
  rw [dense_frame 512 "vaddcdiv_19" _ _ q offset outside]
#axiomsClean original179_frame_run

theorem original180_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original180.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original180Execution M initial).val := Option.some.inj (executed.symm.trans (original180Execution M initial).property)
  rw [same]
  simp only [original180Execution]
  rw [dense_frame 512 "vto_copy_20" _ _ q offset outside]
#axiomsClean original180_frame_run

theorem original181_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original181.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_40" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original181Execution M initial).val := Option.some.inj (executed.symm.trans (original181Execution M initial).property)
  rw [same]
  simp only [original181Execution]
  rw [dense_frame 512 "vmul_40" _ _ q offset outside]
#axiomsClean original181_frame_run

theorem original182_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original182.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original182Execution M initial).val := Option.some.inj (executed.symm.trans (original182Execution M initial).property)
  rw [same]
  simp only [original182Execution]
  rw [dense_frame 512 "vlerp_20" _ _ q offset outside]
#axiomsClean original182_frame_run

theorem original183_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original183.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_41" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original183Execution M initial).val := Option.some.inj (executed.symm.trans (original183Execution M initial).property)
  rw [same]
  simp only [original183Execution]
  rw [dense_frame 512 "vmul_41" _ _ q offset outside]
#axiomsClean original183_frame_run

theorem original184_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original184.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original184Execution M initial).val := Option.some.inj (executed.symm.trans (original184Execution M initial).property)
  rw [same]
  simp only [original184Execution]
  rw [dense_frame 512 "vaddcmul_20" _ _ q offset outside]
#axiomsClean original184_frame_run

theorem original185_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original185.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original185Execution M initial).val := Option.some.inj (executed.symm.trans (original185Execution M initial).property)
  rw [same]
  simp only [original185Execution]
  rw [dense_frame 512 "vsqrt_20" _ _ q offset outside]
#axiomsClean original185_frame_run

theorem original186_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original186.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original186Execution M initial).val := Option.some.inj (executed.symm.trans (original186Execution M initial).property)
  rw [same]
  simp only [original186Execution]
  rw [dense_frame 512 "vdiv_20" _ _ q offset outside]
#axiomsClean original186_frame_run

theorem original187_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original187.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original187Execution M initial).val := Option.some.inj (executed.symm.trans (original187Execution M initial).property)
  rw [same]
  simp only [original187Execution]
  rw [dense_frame 512 "vadd_20" _ _ q offset outside]
#axiomsClean original187_frame_run

theorem original188_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original188.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original188Execution M initial).val := Option.some.inj (executed.symm.trans (original188Execution M initial).property)
  rw [same]
  simp only [original188Execution]
  rw [dense_frame 512 "vaddcdiv_20" _ _ q offset outside]
#axiomsClean original188_frame_run

theorem original189_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original189.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original189Execution M initial).val := Option.some.inj (executed.symm.trans (original189Execution M initial).property)
  rw [same]
  simp only [original189Execution]
  rw [dense_frame 512 "vto_copy_21" _ _ q offset outside]
#axiomsClean original189_frame_run

theorem original190_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original190.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_42" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original190Execution M initial).val := Option.some.inj (executed.symm.trans (original190Execution M initial).property)
  rw [same]
  simp only [original190Execution]
  rw [dense_frame 512 "vmul_42" _ _ q offset outside]
#axiomsClean original190_frame_run

theorem original191_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original191.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original191Execution M initial).val := Option.some.inj (executed.symm.trans (original191Execution M initial).property)
  rw [same]
  simp only [original191Execution]
  rw [dense_frame 512 "vlerp_21" _ _ q offset outside]
#axiomsClean original191_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
