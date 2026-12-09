import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages3
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate192_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate192.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate192Execution M initial).val := Option.some.inj (executed.symm.trans (candidate192Execution M initial).property)
  rw [same]
  simp only [candidate192Execution]
  rw [dense_frame 512 "candidate_vdiv" _ _ q offset outside]
#axiomsClean candidate192_frame_run

theorem candidate193_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate193.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate193Execution M initial).val := Option.some.inj (executed.symm.trans (candidate193Execution M initial).property)
  rw [same]
  simp only [candidate193Execution]
  rw [dense_frame 512 "candidate_vdiv_1" _ _ q offset outside]
#axiomsClean candidate193_frame_run

theorem candidate194_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate194.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate194Execution M initial).val := Option.some.inj (executed.symm.trans (candidate194Execution M initial).property)
  rw [same]
  simp only [candidate194Execution]
  rw [dense_frame 512 "candidate_vdiv_2" _ _ q offset outside]
#axiomsClean candidate194_frame_run

theorem candidate195_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate195.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate195Execution M initial).val := Option.some.inj (executed.symm.trans (candidate195Execution M initial).property)
  rw [same]
  simp only [candidate195Execution]
  rw [dense_frame 512 "candidate_vdiv_3" _ _ q offset outside]
#axiomsClean candidate195_frame_run

theorem candidate196_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate196.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate196Execution M initial).val := Option.some.inj (executed.symm.trans (candidate196Execution M initial).property)
  rw [same]
  simp only [candidate196Execution]
  rw [dense_frame 512 "candidate_vdiv_4" _ _ q offset outside]
#axiomsClean candidate196_frame_run

theorem candidate197_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate197.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate197Execution M initial).val := Option.some.inj (executed.symm.trans (candidate197Execution M initial).property)
  rw [same]
  simp only [candidate197Execution]
  rw [dense_frame 512 "candidate_vdiv_5" _ _ q offset outside]
#axiomsClean candidate197_frame_run

theorem candidate198_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate198.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate198Execution M initial).val := Option.some.inj (executed.symm.trans (candidate198Execution M initial).property)
  rw [same]
  simp only [candidate198Execution]
  rw [dense_frame 512 "candidate_vdiv_6" _ _ q offset outside]
#axiomsClean candidate198_frame_run

theorem candidate199_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate199.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate199Execution M initial).val := Option.some.inj (executed.symm.trans (candidate199Execution M initial).property)
  rw [same]
  simp only [candidate199Execution]
  rw [dense_frame 512 "candidate_vdiv_7" _ _ q offset outside]
#axiomsClean candidate199_frame_run

theorem candidate200_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate200.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate200Execution M initial).val := Option.some.inj (executed.symm.trans (candidate200Execution M initial).property)
  rw [same]
  simp only [candidate200Execution]
  rw [dense_frame 512 "candidate_vdiv_8" _ _ q offset outside]
#axiomsClean candidate200_frame_run

theorem candidate201_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate201.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate201Execution M initial).val := Option.some.inj (executed.symm.trans (candidate201Execution M initial).property)
  rw [same]
  simp only [candidate201Execution]
  rw [dense_frame 512 "candidate_vdiv_9" _ _ q offset outside]
#axiomsClean candidate201_frame_run

theorem candidate202_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate202.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate202Execution M initial).val := Option.some.inj (executed.symm.trans (candidate202Execution M initial).property)
  rw [same]
  simp only [candidate202Execution]
  rw [dense_frame 512 "candidate_vdiv_10" _ _ q offset outside]
#axiomsClean candidate202_frame_run

theorem candidate203_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate203.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate203Execution M initial).val := Option.some.inj (executed.symm.trans (candidate203Execution M initial).property)
  rw [same]
  simp only [candidate203Execution]
  rw [dense_frame 512 "candidate_vdiv_11" _ _ q offset outside]
#axiomsClean candidate203_frame_run

theorem candidate204_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate204.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate204Execution M initial).val := Option.some.inj (executed.symm.trans (candidate204Execution M initial).property)
  rw [same]
  simp only [candidate204Execution]
  rw [dense_frame 512 "candidate_vdiv_12" _ _ q offset outside]
#axiomsClean candidate204_frame_run

theorem candidate205_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate205.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate205Execution M initial).val := Option.some.inj (executed.symm.trans (candidate205Execution M initial).property)
  rw [same]
  simp only [candidate205Execution]
  rw [dense_frame 512 "candidate_vdiv_13" _ _ q offset outside]
#axiomsClean candidate205_frame_run

theorem candidate206_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate206.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate206Execution M initial).val := Option.some.inj (executed.symm.trans (candidate206Execution M initial).property)
  rw [same]
  simp only [candidate206Execution]
  rw [dense_frame 512 "candidate_vdiv_14" _ _ q offset outside]
#axiomsClean candidate206_frame_run

theorem candidate207_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate207.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate207Execution M initial).val := Option.some.inj (executed.symm.trans (candidate207Execution M initial).property)
  rw [same]
  simp only [candidate207Execution]
  rw [dense_frame 512 "candidate_vdiv_15" _ _ q offset outside]
#axiomsClean candidate207_frame_run

theorem candidate208_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate208.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate208Execution M initial).val := Option.some.inj (executed.symm.trans (candidate208Execution M initial).property)
  rw [same]
  simp only [candidate208Execution]
  rw [dense_frame 512 "candidate_vdiv_16" _ _ q offset outside]
#axiomsClean candidate208_frame_run

theorem candidate209_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate209.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate209Execution M initial).val := Option.some.inj (executed.symm.trans (candidate209Execution M initial).property)
  rw [same]
  simp only [candidate209Execution]
  rw [dense_frame 512 "candidate_vdiv_17" _ _ q offset outside]
#axiomsClean candidate209_frame_run

theorem candidate210_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate210.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate210Execution M initial).val := Option.some.inj (executed.symm.trans (candidate210Execution M initial).property)
  rw [same]
  simp only [candidate210Execution]
  rw [dense_frame 512 "candidate_vdiv_18" _ _ q offset outside]
#axiomsClean candidate210_frame_run

theorem candidate211_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate211.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate211Execution M initial).val := Option.some.inj (executed.symm.trans (candidate211Execution M initial).property)
  rw [same]
  simp only [candidate211Execution]
  rw [dense_frame 512 "candidate_vdiv_19" _ _ q offset outside]
#axiomsClean candidate211_frame_run

theorem candidate212_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate212.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate212Execution M initial).val := Option.some.inj (executed.symm.trans (candidate212Execution M initial).property)
  rw [same]
  simp only [candidate212Execution]
  rw [dense_frame 512 "candidate_vdiv_20" _ _ q offset outside]
#axiomsClean candidate212_frame_run

theorem candidate213_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate213.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate213Execution M initial).val := Option.some.inj (executed.symm.trans (candidate213Execution M initial).property)
  rw [same]
  simp only [candidate213Execution]
  rw [dense_frame 512 "candidate_vdiv_21" _ _ q offset outside]
#axiomsClean candidate213_frame_run

theorem candidate214_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate214.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate214Execution M initial).val := Option.some.inj (executed.symm.trans (candidate214Execution M initial).property)
  rw [same]
  simp only [candidate214Execution]
  rw [dense_frame 512 "candidate_vdiv_22" _ _ q offset outside]
#axiomsClean candidate214_frame_run

theorem candidate215_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate215.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate215Execution M initial).val := Option.some.inj (executed.symm.trans (candidate215Execution M initial).property)
  rw [same]
  simp only [candidate215Execution]
  rw [dense_frame 512 "candidate_vdiv_23" _ _ q offset outside]
#axiomsClean candidate215_frame_run

theorem candidate216_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate216.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate216Execution M initial).val := Option.some.inj (executed.symm.trans (candidate216Execution M initial).property)
  rw [same]
  simp only [candidate216Execution]
  rw [dense_frame 512 "candidate_vdiv_24" _ _ q offset outside]
#axiomsClean candidate216_frame_run

theorem candidate217_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate217.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate217Execution M initial).val := Option.some.inj (executed.symm.trans (candidate217Execution M initial).property)
  rw [same]
  simp only [candidate217Execution]
  rw [dense_frame 512 "candidate_vdiv_25" _ _ q offset outside]
#axiomsClean candidate217_frame_run

theorem candidate218_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate218.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate218Execution M initial).val := Option.some.inj (executed.symm.trans (candidate218Execution M initial).property)
  rw [same]
  simp only [candidate218Execution]
  rw [dense_frame 512 "candidate_vdiv_26" _ _ q offset outside]
#axiomsClean candidate218_frame_run

theorem candidate219_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate219.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate219Execution M initial).val := Option.some.inj (executed.symm.trans (candidate219Execution M initial).property)
  rw [same]
  simp only [candidate219Execution]
  rw [dense_frame 512 "candidate_vdiv_27" _ _ q offset outside]
#axiomsClean candidate219_frame_run

theorem candidate220_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate220.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate220Execution M initial).val := Option.some.inj (executed.symm.trans (candidate220Execution M initial).property)
  rw [same]
  simp only [candidate220Execution]
  rw [dense_frame 512 "candidate_vdiv_28" _ _ q offset outside]
#axiomsClean candidate220_frame_run

theorem candidate221_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate221.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate221Execution M initial).val := Option.some.inj (executed.symm.trans (candidate221Execution M initial).property)
  rw [same]
  simp only [candidate221Execution]
  rw [dense_frame 512 "candidate_vdiv_29" _ _ q offset outside]
#axiomsClean candidate221_frame_run

theorem candidate222_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate222.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate222Execution M initial).val := Option.some.inj (executed.symm.trans (candidate222Execution M initial).property)
  rw [same]
  simp only [candidate222Execution]
  rw [dense_frame 512 "candidate_vdiv_30" _ _ q offset outside]
#axiomsClean candidate222_frame_run

theorem candidate223_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate223.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vdiv_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate223Execution M initial).val := Option.some.inj (executed.symm.trans (candidate223Execution M initial).property)
  rw [same]
  simp only [candidate223Execution]
  rw [dense_frame 512 "candidate_vdiv_31" _ _ q offset outside]
#axiomsClean candidate223_frame_run

theorem candidate224_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate224.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate224Execution M initial).val := Option.some.inj (executed.symm.trans (candidate224Execution M initial).property)
  rw [same]
  simp only [candidate224Execution]
  rw [dense_frame 512 "candidate_vadd" _ _ q offset outside]
#axiomsClean candidate224_frame_run

theorem candidate225_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate225.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate225Execution M initial).val := Option.some.inj (executed.symm.trans (candidate225Execution M initial).property)
  rw [same]
  simp only [candidate225Execution]
  rw [dense_frame 512 "candidate_vadd_1" _ _ q offset outside]
#axiomsClean candidate225_frame_run

theorem candidate226_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate226.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate226Execution M initial).val := Option.some.inj (executed.symm.trans (candidate226Execution M initial).property)
  rw [same]
  simp only [candidate226Execution]
  rw [dense_frame 512 "candidate_vadd_2" _ _ q offset outside]
#axiomsClean candidate226_frame_run

theorem candidate227_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate227.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate227Execution M initial).val := Option.some.inj (executed.symm.trans (candidate227Execution M initial).property)
  rw [same]
  simp only [candidate227Execution]
  rw [dense_frame 512 "candidate_vadd_3" _ _ q offset outside]
#axiomsClean candidate227_frame_run

theorem candidate228_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate228.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate228Execution M initial).val := Option.some.inj (executed.symm.trans (candidate228Execution M initial).property)
  rw [same]
  simp only [candidate228Execution]
  rw [dense_frame 512 "candidate_vadd_4" _ _ q offset outside]
#axiomsClean candidate228_frame_run

theorem candidate229_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate229.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate229Execution M initial).val := Option.some.inj (executed.symm.trans (candidate229Execution M initial).property)
  rw [same]
  simp only [candidate229Execution]
  rw [dense_frame 512 "candidate_vadd_5" _ _ q offset outside]
#axiomsClean candidate229_frame_run

theorem candidate230_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate230.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate230Execution M initial).val := Option.some.inj (executed.symm.trans (candidate230Execution M initial).property)
  rw [same]
  simp only [candidate230Execution]
  rw [dense_frame 512 "candidate_vadd_6" _ _ q offset outside]
#axiomsClean candidate230_frame_run

theorem candidate231_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate231.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate231Execution M initial).val := Option.some.inj (executed.symm.trans (candidate231Execution M initial).property)
  rw [same]
  simp only [candidate231Execution]
  rw [dense_frame 512 "candidate_vadd_7" _ _ q offset outside]
#axiomsClean candidate231_frame_run

theorem candidate232_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate232.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate232Execution M initial).val := Option.some.inj (executed.symm.trans (candidate232Execution M initial).property)
  rw [same]
  simp only [candidate232Execution]
  rw [dense_frame 512 "candidate_vadd_8" _ _ q offset outside]
#axiomsClean candidate232_frame_run

theorem candidate233_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate233.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate233Execution M initial).val := Option.some.inj (executed.symm.trans (candidate233Execution M initial).property)
  rw [same]
  simp only [candidate233Execution]
  rw [dense_frame 512 "candidate_vadd_9" _ _ q offset outside]
#axiomsClean candidate233_frame_run

theorem candidate234_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate234.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate234Execution M initial).val := Option.some.inj (executed.symm.trans (candidate234Execution M initial).property)
  rw [same]
  simp only [candidate234Execution]
  rw [dense_frame 512 "candidate_vadd_10" _ _ q offset outside]
#axiomsClean candidate234_frame_run

theorem candidate235_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate235.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate235Execution M initial).val := Option.some.inj (executed.symm.trans (candidate235Execution M initial).property)
  rw [same]
  simp only [candidate235Execution]
  rw [dense_frame 512 "candidate_vadd_11" _ _ q offset outside]
#axiomsClean candidate235_frame_run

theorem candidate236_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate236.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate236Execution M initial).val := Option.some.inj (executed.symm.trans (candidate236Execution M initial).property)
  rw [same]
  simp only [candidate236Execution]
  rw [dense_frame 512 "candidate_vadd_12" _ _ q offset outside]
#axiomsClean candidate236_frame_run

theorem candidate237_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate237.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate237Execution M initial).val := Option.some.inj (executed.symm.trans (candidate237Execution M initial).property)
  rw [same]
  simp only [candidate237Execution]
  rw [dense_frame 512 "candidate_vadd_13" _ _ q offset outside]
#axiomsClean candidate237_frame_run

theorem candidate238_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate238.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate238Execution M initial).val := Option.some.inj (executed.symm.trans (candidate238Execution M initial).property)
  rw [same]
  simp only [candidate238Execution]
  rw [dense_frame 512 "candidate_vadd_14" _ _ q offset outside]
#axiomsClean candidate238_frame_run

theorem candidate239_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate239.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate239Execution M initial).val := Option.some.inj (executed.symm.trans (candidate239Execution M initial).property)
  rw [same]
  simp only [candidate239Execution]
  rw [dense_frame 512 "candidate_vadd_15" _ _ q offset outside]
#axiomsClean candidate239_frame_run

theorem candidate240_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate240.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate240Execution M initial).val := Option.some.inj (executed.symm.trans (candidate240Execution M initial).property)
  rw [same]
  simp only [candidate240Execution]
  rw [dense_frame 512 "candidate_vadd_16" _ _ q offset outside]
#axiomsClean candidate240_frame_run

theorem candidate241_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate241.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate241Execution M initial).val := Option.some.inj (executed.symm.trans (candidate241Execution M initial).property)
  rw [same]
  simp only [candidate241Execution]
  rw [dense_frame 512 "candidate_vadd_17" _ _ q offset outside]
#axiomsClean candidate241_frame_run

theorem candidate242_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate242.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate242Execution M initial).val := Option.some.inj (executed.symm.trans (candidate242Execution M initial).property)
  rw [same]
  simp only [candidate242Execution]
  rw [dense_frame 512 "candidate_vadd_18" _ _ q offset outside]
#axiomsClean candidate242_frame_run

theorem candidate243_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate243.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate243Execution M initial).val := Option.some.inj (executed.symm.trans (candidate243Execution M initial).property)
  rw [same]
  simp only [candidate243Execution]
  rw [dense_frame 512 "candidate_vadd_19" _ _ q offset outside]
#axiomsClean candidate243_frame_run

theorem candidate244_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate244.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate244Execution M initial).val := Option.some.inj (executed.symm.trans (candidate244Execution M initial).property)
  rw [same]
  simp only [candidate244Execution]
  rw [dense_frame 512 "candidate_vadd_20" _ _ q offset outside]
#axiomsClean candidate244_frame_run

theorem candidate245_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate245.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate245Execution M initial).val := Option.some.inj (executed.symm.trans (candidate245Execution M initial).property)
  rw [same]
  simp only [candidate245Execution]
  rw [dense_frame 512 "candidate_vadd_21" _ _ q offset outside]
#axiomsClean candidate245_frame_run

theorem candidate246_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate246.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate246Execution M initial).val := Option.some.inj (executed.symm.trans (candidate246Execution M initial).property)
  rw [same]
  simp only [candidate246Execution]
  rw [dense_frame 512 "candidate_vadd_22" _ _ q offset outside]
#axiomsClean candidate246_frame_run

theorem candidate247_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate247.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate247Execution M initial).val := Option.some.inj (executed.symm.trans (candidate247Execution M initial).property)
  rw [same]
  simp only [candidate247Execution]
  rw [dense_frame 512 "candidate_vadd_23" _ _ q offset outside]
#axiomsClean candidate247_frame_run

theorem candidate248_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate248.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate248Execution M initial).val := Option.some.inj (executed.symm.trans (candidate248Execution M initial).property)
  rw [same]
  simp only [candidate248Execution]
  rw [dense_frame 512 "candidate_vadd_24" _ _ q offset outside]
#axiomsClean candidate248_frame_run

theorem candidate249_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate249.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate249Execution M initial).val := Option.some.inj (executed.symm.trans (candidate249Execution M initial).property)
  rw [same]
  simp only [candidate249Execution]
  rw [dense_frame 512 "candidate_vadd_25" _ _ q offset outside]
#axiomsClean candidate249_frame_run

theorem candidate250_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate250.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate250Execution M initial).val := Option.some.inj (executed.symm.trans (candidate250Execution M initial).property)
  rw [same]
  simp only [candidate250Execution]
  rw [dense_frame 512 "candidate_vadd_26" _ _ q offset outside]
#axiomsClean candidate250_frame_run

theorem candidate251_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate251.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate251Execution M initial).val := Option.some.inj (executed.symm.trans (candidate251Execution M initial).property)
  rw [same]
  simp only [candidate251Execution]
  rw [dense_frame 512 "candidate_vadd_27" _ _ q offset outside]
#axiomsClean candidate251_frame_run

theorem candidate252_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate252.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate252Execution M initial).val := Option.some.inj (executed.symm.trans (candidate252Execution M initial).property)
  rw [same]
  simp only [candidate252Execution]
  rw [dense_frame 512 "candidate_vadd_28" _ _ q offset outside]
#axiomsClean candidate252_frame_run

theorem candidate253_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate253.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate253Execution M initial).val := Option.some.inj (executed.symm.trans (candidate253Execution M initial).property)
  rw [same]
  simp only [candidate253Execution]
  rw [dense_frame 512 "candidate_vadd_29" _ _ q offset outside]
#axiomsClean candidate253_frame_run

theorem candidate254_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate254.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate254Execution M initial).val := Option.some.inj (executed.symm.trans (candidate254Execution M initial).property)
  rw [same]
  simp only [candidate254Execution]
  rw [dense_frame 512 "candidate_vadd_30" _ _ q offset outside]
#axiomsClean candidate254_frame_run

theorem candidate255_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate255.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vadd_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate255Execution M initial).val := Option.some.inj (executed.symm.trans (candidate255Execution M initial).property)
  rw [same]
  simp only [candidate255Execution]
  rw [dense_frame 512 "candidate_vadd_31" _ _ q offset outside]
#axiomsClean candidate255_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
