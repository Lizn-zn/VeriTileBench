import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages4
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original256_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original256.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original256Execution M initial).val := Option.some.inj (executed.symm.trans (original256Execution M initial).property)
  rw [same]
  simp only [original256Execution]
  rw [dense_frame 512 "vaddcmul_28" _ _ q offset outside]
#axiomsClean original256_frame_run

theorem original257_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original257.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original257Execution M initial).val := Option.some.inj (executed.symm.trans (original257Execution M initial).property)
  rw [same]
  simp only [original257Execution]
  rw [dense_frame 512 "vsqrt_28" _ _ q offset outside]
#axiomsClean original257_frame_run

theorem original258_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original258.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original258Execution M initial).val := Option.some.inj (executed.symm.trans (original258Execution M initial).property)
  rw [same]
  simp only [original258Execution]
  rw [dense_frame 512 "vdiv_28" _ _ q offset outside]
#axiomsClean original258_frame_run

theorem original259_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original259.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original259Execution M initial).val := Option.some.inj (executed.symm.trans (original259Execution M initial).property)
  rw [same]
  simp only [original259Execution]
  rw [dense_frame 512 "vadd_28" _ _ q offset outside]
#axiomsClean original259_frame_run

theorem original260_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original260.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original260Execution M initial).val := Option.some.inj (executed.symm.trans (original260Execution M initial).property)
  rw [same]
  simp only [original260Execution]
  rw [dense_frame 512 "vaddcdiv_28" _ _ q offset outside]
#axiomsClean original260_frame_run

theorem original261_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original261.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original261Execution M initial).val := Option.some.inj (executed.symm.trans (original261Execution M initial).property)
  rw [same]
  simp only [original261Execution]
  rw [dense_frame 512 "vto_copy_29" _ _ q offset outside]
#axiomsClean original261_frame_run

theorem original262_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original262.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_58" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original262Execution M initial).val := Option.some.inj (executed.symm.trans (original262Execution M initial).property)
  rw [same]
  simp only [original262Execution]
  rw [dense_frame 512 "vmul_58" _ _ q offset outside]
#axiomsClean original262_frame_run

theorem original263_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original263.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original263Execution M initial).val := Option.some.inj (executed.symm.trans (original263Execution M initial).property)
  rw [same]
  simp only [original263Execution]
  rw [dense_frame 512 "vlerp_29" _ _ q offset outside]
#axiomsClean original263_frame_run

theorem original264_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original264.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_59" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original264Execution M initial).val := Option.some.inj (executed.symm.trans (original264Execution M initial).property)
  rw [same]
  simp only [original264Execution]
  rw [dense_frame 512 "vmul_59" _ _ q offset outside]
#axiomsClean original264_frame_run

theorem original265_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original265.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original265Execution M initial).val := Option.some.inj (executed.symm.trans (original265Execution M initial).property)
  rw [same]
  simp only [original265Execution]
  rw [dense_frame 512 "vaddcmul_29" _ _ q offset outside]
#axiomsClean original265_frame_run

theorem original266_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original266.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original266Execution M initial).val := Option.some.inj (executed.symm.trans (original266Execution M initial).property)
  rw [same]
  simp only [original266Execution]
  rw [dense_frame 512 "vsqrt_29" _ _ q offset outside]
#axiomsClean original266_frame_run

theorem original267_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original267.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original267Execution M initial).val := Option.some.inj (executed.symm.trans (original267Execution M initial).property)
  rw [same]
  simp only [original267Execution]
  rw [dense_frame 512 "vdiv_29" _ _ q offset outside]
#axiomsClean original267_frame_run

theorem original268_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original268.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original268Execution M initial).val := Option.some.inj (executed.symm.trans (original268Execution M initial).property)
  rw [same]
  simp only [original268Execution]
  rw [dense_frame 512 "vadd_29" _ _ q offset outside]
#axiomsClean original268_frame_run

theorem original269_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original269.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original269Execution M initial).val := Option.some.inj (executed.symm.trans (original269Execution M initial).property)
  rw [same]
  simp only [original269Execution]
  rw [dense_frame 512 "vaddcdiv_29" _ _ q offset outside]
#axiomsClean original269_frame_run

theorem original270_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original270.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original270Execution M initial).val := Option.some.inj (executed.symm.trans (original270Execution M initial).property)
  rw [same]
  simp only [original270Execution]
  rw [dense_frame 512 "vto_copy_30" _ _ q offset outside]
#axiomsClean original270_frame_run

theorem original271_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original271.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_60" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original271Execution M initial).val := Option.some.inj (executed.symm.trans (original271Execution M initial).property)
  rw [same]
  simp only [original271Execution]
  rw [dense_frame 512 "vmul_60" _ _ q offset outside]
#axiomsClean original271_frame_run

theorem original272_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original272.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original272Execution M initial).val := Option.some.inj (executed.symm.trans (original272Execution M initial).property)
  rw [same]
  simp only [original272Execution]
  rw [dense_frame 512 "vlerp_30" _ _ q offset outside]
#axiomsClean original272_frame_run

theorem original273_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original273.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_61" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original273Execution M initial).val := Option.some.inj (executed.symm.trans (original273Execution M initial).property)
  rw [same]
  simp only [original273Execution]
  rw [dense_frame 512 "vmul_61" _ _ q offset outside]
#axiomsClean original273_frame_run

theorem original274_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original274.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original274Execution M initial).val := Option.some.inj (executed.symm.trans (original274Execution M initial).property)
  rw [same]
  simp only [original274Execution]
  rw [dense_frame 512 "vaddcmul_30" _ _ q offset outside]
#axiomsClean original274_frame_run

theorem original275_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original275.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original275Execution M initial).val := Option.some.inj (executed.symm.trans (original275Execution M initial).property)
  rw [same]
  simp only [original275Execution]
  rw [dense_frame 512 "vsqrt_30" _ _ q offset outside]
#axiomsClean original275_frame_run

theorem original276_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original276.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original276Execution M initial).val := Option.some.inj (executed.symm.trans (original276Execution M initial).property)
  rw [same]
  simp only [original276Execution]
  rw [dense_frame 512 "vdiv_30" _ _ q offset outside]
#axiomsClean original276_frame_run

theorem original277_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original277.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original277Execution M initial).val := Option.some.inj (executed.symm.trans (original277Execution M initial).property)
  rw [same]
  simp only [original277Execution]
  rw [dense_frame 512 "vadd_30" _ _ q offset outside]
#axiomsClean original277_frame_run

theorem original278_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original278.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original278Execution M initial).val := Option.some.inj (executed.symm.trans (original278Execution M initial).property)
  rw [same]
  simp only [original278Execution]
  rw [dense_frame 512 "vaddcdiv_30" _ _ q offset outside]
#axiomsClean original278_frame_run

theorem original279_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original279.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original279Execution M initial).val := Option.some.inj (executed.symm.trans (original279Execution M initial).property)
  rw [same]
  simp only [original279Execution]
  rw [dense_frame 512 "vto_copy_31" _ _ q offset outside]
#axiomsClean original279_frame_run

theorem original280_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original280.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_62" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original280Execution M initial).val := Option.some.inj (executed.symm.trans (original280Execution M initial).property)
  rw [same]
  simp only [original280Execution]
  rw [dense_frame 512 "vmul_62" _ _ q offset outside]
#axiomsClean original280_frame_run

theorem original281_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original281.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original281Execution M initial).val := Option.some.inj (executed.symm.trans (original281Execution M initial).property)
  rw [same]
  simp only [original281Execution]
  rw [dense_frame 512 "vlerp_31" _ _ q offset outside]
#axiomsClean original281_frame_run

theorem original282_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original282.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_63" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original282Execution M initial).val := Option.some.inj (executed.symm.trans (original282Execution M initial).property)
  rw [same]
  simp only [original282Execution]
  rw [dense_frame 512 "vmul_63" _ _ q offset outside]
#axiomsClean original282_frame_run

theorem original283_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original283.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original283Execution M initial).val := Option.some.inj (executed.symm.trans (original283Execution M initial).property)
  rw [same]
  simp only [original283Execution]
  rw [dense_frame 512 "vaddcmul_31" _ _ q offset outside]
#axiomsClean original283_frame_run

theorem original284_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original284.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original284Execution M initial).val := Option.some.inj (executed.symm.trans (original284Execution M initial).property)
  rw [same]
  simp only [original284Execution]
  rw [dense_frame 512 "vsqrt_31" _ _ q offset outside]
#axiomsClean original284_frame_run

theorem original285_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original285.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original285Execution M initial).val := Option.some.inj (executed.symm.trans (original285Execution M initial).property)
  rw [same]
  simp only [original285Execution]
  rw [dense_frame 512 "vdiv_31" _ _ q offset outside]
#axiomsClean original285_frame_run

theorem original286_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original286.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original286Execution M initial).val := Option.some.inj (executed.symm.trans (original286Execution M initial).property)
  rw [same]
  simp only [original286Execution]
  rw [dense_frame 512 "vadd_31" _ _ q offset outside]
#axiomsClean original286_frame_run

theorem original287_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original287.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original287Execution M initial).val := Option.some.inj (executed.symm.trans (original287Execution M initial).property)
  rw [same]
  simp only [original287Execution]
  rw [dense_frame 512 "vaddcdiv_31" _ _ q offset outside]
#axiomsClean original287_frame_run

theorem original288_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original288.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vstack" ∨ 16384≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original288Execution M initial).val := Option.some.inj (executed.symm.trans (original288Execution M initial).property)
  rw [same]
  simp only [original288Execution]
  rw [dense_frame 16384 "vstack" _ _ q offset outside]
#axiomsClean original288_frame_run

theorem original289_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original289.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"out" ∨ 16384≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original289Execution M initial).val := Option.some.inj (executed.symm.trans (original289Execution M initial).property)
  rw [same]
  simp only [original289Execution]
  rw [dense_frame 16384 "out" _ _ q offset outside]
#axiomsClean original289_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
