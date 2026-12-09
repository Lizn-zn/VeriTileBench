import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages3
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original192_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original192.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_43" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original192Execution M initial).val := Option.some.inj (executed.symm.trans (original192Execution M initial).property)
  rw [same]
  simp only [original192Execution]
  rw [dense_frame 512 "vmul_43" _ _ q offset outside]
#axiomsClean original192_frame_run

theorem original193_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original193.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original193Execution M initial).val := Option.some.inj (executed.symm.trans (original193Execution M initial).property)
  rw [same]
  simp only [original193Execution]
  rw [dense_frame 512 "vaddcmul_21" _ _ q offset outside]
#axiomsClean original193_frame_run

theorem original194_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original194.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original194Execution M initial).val := Option.some.inj (executed.symm.trans (original194Execution M initial).property)
  rw [same]
  simp only [original194Execution]
  rw [dense_frame 512 "vsqrt_21" _ _ q offset outside]
#axiomsClean original194_frame_run

theorem original195_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original195.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original195Execution M initial).val := Option.some.inj (executed.symm.trans (original195Execution M initial).property)
  rw [same]
  simp only [original195Execution]
  rw [dense_frame 512 "vdiv_21" _ _ q offset outside]
#axiomsClean original195_frame_run

theorem original196_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original196.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original196Execution M initial).val := Option.some.inj (executed.symm.trans (original196Execution M initial).property)
  rw [same]
  simp only [original196Execution]
  rw [dense_frame 512 "vadd_21" _ _ q offset outside]
#axiomsClean original196_frame_run

theorem original197_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original197.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original197Execution M initial).val := Option.some.inj (executed.symm.trans (original197Execution M initial).property)
  rw [same]
  simp only [original197Execution]
  rw [dense_frame 512 "vaddcdiv_21" _ _ q offset outside]
#axiomsClean original197_frame_run

theorem original198_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original198.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original198Execution M initial).val := Option.some.inj (executed.symm.trans (original198Execution M initial).property)
  rw [same]
  simp only [original198Execution]
  rw [dense_frame 512 "vto_copy_22" _ _ q offset outside]
#axiomsClean original198_frame_run

theorem original199_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original199.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_44" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original199Execution M initial).val := Option.some.inj (executed.symm.trans (original199Execution M initial).property)
  rw [same]
  simp only [original199Execution]
  rw [dense_frame 512 "vmul_44" _ _ q offset outside]
#axiomsClean original199_frame_run

theorem original200_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original200.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original200Execution M initial).val := Option.some.inj (executed.symm.trans (original200Execution M initial).property)
  rw [same]
  simp only [original200Execution]
  rw [dense_frame 512 "vlerp_22" _ _ q offset outside]
#axiomsClean original200_frame_run

theorem original201_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original201.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_45" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original201Execution M initial).val := Option.some.inj (executed.symm.trans (original201Execution M initial).property)
  rw [same]
  simp only [original201Execution]
  rw [dense_frame 512 "vmul_45" _ _ q offset outside]
#axiomsClean original201_frame_run

theorem original202_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original202.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original202Execution M initial).val := Option.some.inj (executed.symm.trans (original202Execution M initial).property)
  rw [same]
  simp only [original202Execution]
  rw [dense_frame 512 "vaddcmul_22" _ _ q offset outside]
#axiomsClean original202_frame_run

theorem original203_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original203.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original203Execution M initial).val := Option.some.inj (executed.symm.trans (original203Execution M initial).property)
  rw [same]
  simp only [original203Execution]
  rw [dense_frame 512 "vsqrt_22" _ _ q offset outside]
#axiomsClean original203_frame_run

theorem original204_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original204.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original204Execution M initial).val := Option.some.inj (executed.symm.trans (original204Execution M initial).property)
  rw [same]
  simp only [original204Execution]
  rw [dense_frame 512 "vdiv_22" _ _ q offset outside]
#axiomsClean original204_frame_run

theorem original205_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original205.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original205Execution M initial).val := Option.some.inj (executed.symm.trans (original205Execution M initial).property)
  rw [same]
  simp only [original205Execution]
  rw [dense_frame 512 "vadd_22" _ _ q offset outside]
#axiomsClean original205_frame_run

theorem original206_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original206.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original206Execution M initial).val := Option.some.inj (executed.symm.trans (original206Execution M initial).property)
  rw [same]
  simp only [original206Execution]
  rw [dense_frame 512 "vaddcdiv_22" _ _ q offset outside]
#axiomsClean original206_frame_run

theorem original207_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original207.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original207Execution M initial).val := Option.some.inj (executed.symm.trans (original207Execution M initial).property)
  rw [same]
  simp only [original207Execution]
  rw [dense_frame 512 "vto_copy_23" _ _ q offset outside]
#axiomsClean original207_frame_run

theorem original208_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original208.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_46" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original208Execution M initial).val := Option.some.inj (executed.symm.trans (original208Execution M initial).property)
  rw [same]
  simp only [original208Execution]
  rw [dense_frame 512 "vmul_46" _ _ q offset outside]
#axiomsClean original208_frame_run

theorem original209_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original209.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original209Execution M initial).val := Option.some.inj (executed.symm.trans (original209Execution M initial).property)
  rw [same]
  simp only [original209Execution]
  rw [dense_frame 512 "vlerp_23" _ _ q offset outside]
#axiomsClean original209_frame_run

theorem original210_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original210.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_47" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original210Execution M initial).val := Option.some.inj (executed.symm.trans (original210Execution M initial).property)
  rw [same]
  simp only [original210Execution]
  rw [dense_frame 512 "vmul_47" _ _ q offset outside]
#axiomsClean original210_frame_run

theorem original211_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original211.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original211Execution M initial).val := Option.some.inj (executed.symm.trans (original211Execution M initial).property)
  rw [same]
  simp only [original211Execution]
  rw [dense_frame 512 "vaddcmul_23" _ _ q offset outside]
#axiomsClean original211_frame_run

theorem original212_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original212.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original212Execution M initial).val := Option.some.inj (executed.symm.trans (original212Execution M initial).property)
  rw [same]
  simp only [original212Execution]
  rw [dense_frame 512 "vsqrt_23" _ _ q offset outside]
#axiomsClean original212_frame_run

theorem original213_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original213.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original213Execution M initial).val := Option.some.inj (executed.symm.trans (original213Execution M initial).property)
  rw [same]
  simp only [original213Execution]
  rw [dense_frame 512 "vdiv_23" _ _ q offset outside]
#axiomsClean original213_frame_run

theorem original214_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original214.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original214Execution M initial).val := Option.some.inj (executed.symm.trans (original214Execution M initial).property)
  rw [same]
  simp only [original214Execution]
  rw [dense_frame 512 "vadd_23" _ _ q offset outside]
#axiomsClean original214_frame_run

theorem original215_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original215.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original215Execution M initial).val := Option.some.inj (executed.symm.trans (original215Execution M initial).property)
  rw [same]
  simp only [original215Execution]
  rw [dense_frame 512 "vaddcdiv_23" _ _ q offset outside]
#axiomsClean original215_frame_run

theorem original216_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original216.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original216Execution M initial).val := Option.some.inj (executed.symm.trans (original216Execution M initial).property)
  rw [same]
  simp only [original216Execution]
  rw [dense_frame 512 "vto_copy_24" _ _ q offset outside]
#axiomsClean original216_frame_run

theorem original217_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original217.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_48" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original217Execution M initial).val := Option.some.inj (executed.symm.trans (original217Execution M initial).property)
  rw [same]
  simp only [original217Execution]
  rw [dense_frame 512 "vmul_48" _ _ q offset outside]
#axiomsClean original217_frame_run

theorem original218_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original218.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original218Execution M initial).val := Option.some.inj (executed.symm.trans (original218Execution M initial).property)
  rw [same]
  simp only [original218Execution]
  rw [dense_frame 512 "vlerp_24" _ _ q offset outside]
#axiomsClean original218_frame_run

theorem original219_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original219.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_49" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original219Execution M initial).val := Option.some.inj (executed.symm.trans (original219Execution M initial).property)
  rw [same]
  simp only [original219Execution]
  rw [dense_frame 512 "vmul_49" _ _ q offset outside]
#axiomsClean original219_frame_run

theorem original220_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original220.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original220Execution M initial).val := Option.some.inj (executed.symm.trans (original220Execution M initial).property)
  rw [same]
  simp only [original220Execution]
  rw [dense_frame 512 "vaddcmul_24" _ _ q offset outside]
#axiomsClean original220_frame_run

theorem original221_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original221.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original221Execution M initial).val := Option.some.inj (executed.symm.trans (original221Execution M initial).property)
  rw [same]
  simp only [original221Execution]
  rw [dense_frame 512 "vsqrt_24" _ _ q offset outside]
#axiomsClean original221_frame_run

theorem original222_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original222.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original222Execution M initial).val := Option.some.inj (executed.symm.trans (original222Execution M initial).property)
  rw [same]
  simp only [original222Execution]
  rw [dense_frame 512 "vdiv_24" _ _ q offset outside]
#axiomsClean original222_frame_run

theorem original223_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original223.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original223Execution M initial).val := Option.some.inj (executed.symm.trans (original223Execution M initial).property)
  rw [same]
  simp only [original223Execution]
  rw [dense_frame 512 "vadd_24" _ _ q offset outside]
#axiomsClean original223_frame_run

theorem original224_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original224.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original224Execution M initial).val := Option.some.inj (executed.symm.trans (original224Execution M initial).property)
  rw [same]
  simp only [original224Execution]
  rw [dense_frame 512 "vaddcdiv_24" _ _ q offset outside]
#axiomsClean original224_frame_run

theorem original225_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original225.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original225Execution M initial).val := Option.some.inj (executed.symm.trans (original225Execution M initial).property)
  rw [same]
  simp only [original225Execution]
  rw [dense_frame 512 "vto_copy_25" _ _ q offset outside]
#axiomsClean original225_frame_run

theorem original226_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original226.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_50" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original226Execution M initial).val := Option.some.inj (executed.symm.trans (original226Execution M initial).property)
  rw [same]
  simp only [original226Execution]
  rw [dense_frame 512 "vmul_50" _ _ q offset outside]
#axiomsClean original226_frame_run

theorem original227_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original227.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original227Execution M initial).val := Option.some.inj (executed.symm.trans (original227Execution M initial).property)
  rw [same]
  simp only [original227Execution]
  rw [dense_frame 512 "vlerp_25" _ _ q offset outside]
#axiomsClean original227_frame_run

theorem original228_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original228.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_51" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original228Execution M initial).val := Option.some.inj (executed.symm.trans (original228Execution M initial).property)
  rw [same]
  simp only [original228Execution]
  rw [dense_frame 512 "vmul_51" _ _ q offset outside]
#axiomsClean original228_frame_run

theorem original229_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original229.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original229Execution M initial).val := Option.some.inj (executed.symm.trans (original229Execution M initial).property)
  rw [same]
  simp only [original229Execution]
  rw [dense_frame 512 "vaddcmul_25" _ _ q offset outside]
#axiomsClean original229_frame_run

theorem original230_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original230.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original230Execution M initial).val := Option.some.inj (executed.symm.trans (original230Execution M initial).property)
  rw [same]
  simp only [original230Execution]
  rw [dense_frame 512 "vsqrt_25" _ _ q offset outside]
#axiomsClean original230_frame_run

theorem original231_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original231.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original231Execution M initial).val := Option.some.inj (executed.symm.trans (original231Execution M initial).property)
  rw [same]
  simp only [original231Execution]
  rw [dense_frame 512 "vdiv_25" _ _ q offset outside]
#axiomsClean original231_frame_run

theorem original232_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original232.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original232Execution M initial).val := Option.some.inj (executed.symm.trans (original232Execution M initial).property)
  rw [same]
  simp only [original232Execution]
  rw [dense_frame 512 "vadd_25" _ _ q offset outside]
#axiomsClean original232_frame_run

theorem original233_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original233.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original233Execution M initial).val := Option.some.inj (executed.symm.trans (original233Execution M initial).property)
  rw [same]
  simp only [original233Execution]
  rw [dense_frame 512 "vaddcdiv_25" _ _ q offset outside]
#axiomsClean original233_frame_run

theorem original234_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original234.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original234Execution M initial).val := Option.some.inj (executed.symm.trans (original234Execution M initial).property)
  rw [same]
  simp only [original234Execution]
  rw [dense_frame 512 "vto_copy_26" _ _ q offset outside]
#axiomsClean original234_frame_run

theorem original235_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original235.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_52" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original235Execution M initial).val := Option.some.inj (executed.symm.trans (original235Execution M initial).property)
  rw [same]
  simp only [original235Execution]
  rw [dense_frame 512 "vmul_52" _ _ q offset outside]
#axiomsClean original235_frame_run

theorem original236_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original236.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original236Execution M initial).val := Option.some.inj (executed.symm.trans (original236Execution M initial).property)
  rw [same]
  simp only [original236Execution]
  rw [dense_frame 512 "vlerp_26" _ _ q offset outside]
#axiomsClean original236_frame_run

theorem original237_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original237.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_53" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original237Execution M initial).val := Option.some.inj (executed.symm.trans (original237Execution M initial).property)
  rw [same]
  simp only [original237Execution]
  rw [dense_frame 512 "vmul_53" _ _ q offset outside]
#axiomsClean original237_frame_run

theorem original238_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original238.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original238Execution M initial).val := Option.some.inj (executed.symm.trans (original238Execution M initial).property)
  rw [same]
  simp only [original238Execution]
  rw [dense_frame 512 "vaddcmul_26" _ _ q offset outside]
#axiomsClean original238_frame_run

theorem original239_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original239.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original239Execution M initial).val := Option.some.inj (executed.symm.trans (original239Execution M initial).property)
  rw [same]
  simp only [original239Execution]
  rw [dense_frame 512 "vsqrt_26" _ _ q offset outside]
#axiomsClean original239_frame_run

theorem original240_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original240.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original240Execution M initial).val := Option.some.inj (executed.symm.trans (original240Execution M initial).property)
  rw [same]
  simp only [original240Execution]
  rw [dense_frame 512 "vdiv_26" _ _ q offset outside]
#axiomsClean original240_frame_run

theorem original241_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original241.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original241Execution M initial).val := Option.some.inj (executed.symm.trans (original241Execution M initial).property)
  rw [same]
  simp only [original241Execution]
  rw [dense_frame 512 "vadd_26" _ _ q offset outside]
#axiomsClean original241_frame_run

theorem original242_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original242.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original242Execution M initial).val := Option.some.inj (executed.symm.trans (original242Execution M initial).property)
  rw [same]
  simp only [original242Execution]
  rw [dense_frame 512 "vaddcdiv_26" _ _ q offset outside]
#axiomsClean original242_frame_run

theorem original243_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original243.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original243Execution M initial).val := Option.some.inj (executed.symm.trans (original243Execution M initial).property)
  rw [same]
  simp only [original243Execution]
  rw [dense_frame 512 "vto_copy_27" _ _ q offset outside]
#axiomsClean original243_frame_run

theorem original244_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original244.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_54" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original244Execution M initial).val := Option.some.inj (executed.symm.trans (original244Execution M initial).property)
  rw [same]
  simp only [original244Execution]
  rw [dense_frame 512 "vmul_54" _ _ q offset outside]
#axiomsClean original244_frame_run

theorem original245_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original245.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original245Execution M initial).val := Option.some.inj (executed.symm.trans (original245Execution M initial).property)
  rw [same]
  simp only [original245Execution]
  rw [dense_frame 512 "vlerp_27" _ _ q offset outside]
#axiomsClean original245_frame_run

theorem original246_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original246.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_55" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original246Execution M initial).val := Option.some.inj (executed.symm.trans (original246Execution M initial).property)
  rw [same]
  simp only [original246Execution]
  rw [dense_frame 512 "vmul_55" _ _ q offset outside]
#axiomsClean original246_frame_run

theorem original247_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original247.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcmul_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original247Execution M initial).val := Option.some.inj (executed.symm.trans (original247Execution M initial).property)
  rw [same]
  simp only [original247Execution]
  rw [dense_frame 512 "vaddcmul_27" _ _ q offset outside]
#axiomsClean original247_frame_run

theorem original248_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original248.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vsqrt_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original248Execution M initial).val := Option.some.inj (executed.symm.trans (original248Execution M initial).property)
  rw [same]
  simp only [original248Execution]
  rw [dense_frame 512 "vsqrt_27" _ _ q offset outside]
#axiomsClean original248_frame_run

theorem original249_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original249.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vdiv_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original249Execution M initial).val := Option.some.inj (executed.symm.trans (original249Execution M initial).property)
  rw [same]
  simp only [original249Execution]
  rw [dense_frame 512 "vdiv_27" _ _ q offset outside]
#axiomsClean original249_frame_run

theorem original250_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original250.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vadd_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original250Execution M initial).val := Option.some.inj (executed.symm.trans (original250Execution M initial).property)
  rw [same]
  simp only [original250Execution]
  rw [dense_frame 512 "vadd_27" _ _ q offset outside]
#axiomsClean original250_frame_run

theorem original251_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original251.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vaddcdiv_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original251Execution M initial).val := Option.some.inj (executed.symm.trans (original251Execution M initial).property)
  rw [same]
  simp only [original251Execution]
  rw [dense_frame 512 "vaddcdiv_27" _ _ q offset outside]
#axiomsClean original251_frame_run

theorem original252_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original252.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vto_copy_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original252Execution M initial).val := Option.some.inj (executed.symm.trans (original252Execution M initial).property)
  rw [same]
  simp only [original252Execution]
  rw [dense_frame 512 "vto_copy_28" _ _ q offset outside]
#axiomsClean original252_frame_run

theorem original253_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original253.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_56" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original253Execution M initial).val := Option.some.inj (executed.symm.trans (original253Execution M initial).property)
  rw [same]
  simp only [original253Execution]
  rw [dense_frame 512 "vmul_56" _ _ q offset outside]
#axiomsClean original253_frame_run

theorem original254_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original254.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vlerp_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original254Execution M initial).val := Option.some.inj (executed.symm.trans (original254Execution M initial).property)
  rw [same]
  simp only [original254Execution]
  rw [dense_frame 512 "vlerp_28" _ _ q offset outside]
#axiomsClean original254_frame_run

theorem original255_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) original255.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"vmul_57" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(original255Execution M initial).val := Option.some.inj (executed.symm.trans (original255Execution M initial).property)
  rw [same]
  simp only [original255Execution]
  rw [dense_frame 512 "vmul_57" _ _ q offset outside]
#axiomsClean original255_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
