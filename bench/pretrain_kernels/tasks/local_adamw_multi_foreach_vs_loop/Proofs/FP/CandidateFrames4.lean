import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages4
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem candidate256_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate256.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate256Execution M initial).val := Option.some.inj (executed.symm.trans (candidate256Execution M initial).property)
  rw [same]
  simp only [candidate256Execution]
  rw [dense_frame 512 "candidate_vaddcdiv" _ _ q offset outside]
#axiomsClean candidate256_frame_run

theorem candidate257_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate257.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_1" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate257Execution M initial).val := Option.some.inj (executed.symm.trans (candidate257Execution M initial).property)
  rw [same]
  simp only [candidate257Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_1" _ _ q offset outside]
#axiomsClean candidate257_frame_run

theorem candidate258_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate258.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_2" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate258Execution M initial).val := Option.some.inj (executed.symm.trans (candidate258Execution M initial).property)
  rw [same]
  simp only [candidate258Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_2" _ _ q offset outside]
#axiomsClean candidate258_frame_run

theorem candidate259_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate259.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_3" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate259Execution M initial).val := Option.some.inj (executed.symm.trans (candidate259Execution M initial).property)
  rw [same]
  simp only [candidate259Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_3" _ _ q offset outside]
#axiomsClean candidate259_frame_run

theorem candidate260_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate260.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_4" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate260Execution M initial).val := Option.some.inj (executed.symm.trans (candidate260Execution M initial).property)
  rw [same]
  simp only [candidate260Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_4" _ _ q offset outside]
#axiomsClean candidate260_frame_run

theorem candidate261_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate261.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_5" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate261Execution M initial).val := Option.some.inj (executed.symm.trans (candidate261Execution M initial).property)
  rw [same]
  simp only [candidate261Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_5" _ _ q offset outside]
#axiomsClean candidate261_frame_run

theorem candidate262_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate262.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_6" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate262Execution M initial).val := Option.some.inj (executed.symm.trans (candidate262Execution M initial).property)
  rw [same]
  simp only [candidate262Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_6" _ _ q offset outside]
#axiomsClean candidate262_frame_run

theorem candidate263_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate263.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_7" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate263Execution M initial).val := Option.some.inj (executed.symm.trans (candidate263Execution M initial).property)
  rw [same]
  simp only [candidate263Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_7" _ _ q offset outside]
#axiomsClean candidate263_frame_run

theorem candidate264_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate264.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_8" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate264Execution M initial).val := Option.some.inj (executed.symm.trans (candidate264Execution M initial).property)
  rw [same]
  simp only [candidate264Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_8" _ _ q offset outside]
#axiomsClean candidate264_frame_run

theorem candidate265_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate265.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_9" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate265Execution M initial).val := Option.some.inj (executed.symm.trans (candidate265Execution M initial).property)
  rw [same]
  simp only [candidate265Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_9" _ _ q offset outside]
#axiomsClean candidate265_frame_run

theorem candidate266_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate266.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_10" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate266Execution M initial).val := Option.some.inj (executed.symm.trans (candidate266Execution M initial).property)
  rw [same]
  simp only [candidate266Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_10" _ _ q offset outside]
#axiomsClean candidate266_frame_run

theorem candidate267_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate267.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_11" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate267Execution M initial).val := Option.some.inj (executed.symm.trans (candidate267Execution M initial).property)
  rw [same]
  simp only [candidate267Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_11" _ _ q offset outside]
#axiomsClean candidate267_frame_run

theorem candidate268_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate268.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_12" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate268Execution M initial).val := Option.some.inj (executed.symm.trans (candidate268Execution M initial).property)
  rw [same]
  simp only [candidate268Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_12" _ _ q offset outside]
#axiomsClean candidate268_frame_run

theorem candidate269_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate269.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_13" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate269Execution M initial).val := Option.some.inj (executed.symm.trans (candidate269Execution M initial).property)
  rw [same]
  simp only [candidate269Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_13" _ _ q offset outside]
#axiomsClean candidate269_frame_run

theorem candidate270_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate270.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_14" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate270Execution M initial).val := Option.some.inj (executed.symm.trans (candidate270Execution M initial).property)
  rw [same]
  simp only [candidate270Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_14" _ _ q offset outside]
#axiomsClean candidate270_frame_run

theorem candidate271_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate271.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_15" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate271Execution M initial).val := Option.some.inj (executed.symm.trans (candidate271Execution M initial).property)
  rw [same]
  simp only [candidate271Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_15" _ _ q offset outside]
#axiomsClean candidate271_frame_run

theorem candidate272_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate272.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_16" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate272Execution M initial).val := Option.some.inj (executed.symm.trans (candidate272Execution M initial).property)
  rw [same]
  simp only [candidate272Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_16" _ _ q offset outside]
#axiomsClean candidate272_frame_run

theorem candidate273_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate273.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_17" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate273Execution M initial).val := Option.some.inj (executed.symm.trans (candidate273Execution M initial).property)
  rw [same]
  simp only [candidate273Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_17" _ _ q offset outside]
#axiomsClean candidate273_frame_run

theorem candidate274_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate274.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_18" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate274Execution M initial).val := Option.some.inj (executed.symm.trans (candidate274Execution M initial).property)
  rw [same]
  simp only [candidate274Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_18" _ _ q offset outside]
#axiomsClean candidate274_frame_run

theorem candidate275_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate275.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_19" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate275Execution M initial).val := Option.some.inj (executed.symm.trans (candidate275Execution M initial).property)
  rw [same]
  simp only [candidate275Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_19" _ _ q offset outside]
#axiomsClean candidate275_frame_run

theorem candidate276_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate276.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_20" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate276Execution M initial).val := Option.some.inj (executed.symm.trans (candidate276Execution M initial).property)
  rw [same]
  simp only [candidate276Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_20" _ _ q offset outside]
#axiomsClean candidate276_frame_run

theorem candidate277_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate277.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_21" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate277Execution M initial).val := Option.some.inj (executed.symm.trans (candidate277Execution M initial).property)
  rw [same]
  simp only [candidate277Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_21" _ _ q offset outside]
#axiomsClean candidate277_frame_run

theorem candidate278_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate278.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_22" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate278Execution M initial).val := Option.some.inj (executed.symm.trans (candidate278Execution M initial).property)
  rw [same]
  simp only [candidate278Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_22" _ _ q offset outside]
#axiomsClean candidate278_frame_run

theorem candidate279_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate279.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_23" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate279Execution M initial).val := Option.some.inj (executed.symm.trans (candidate279Execution M initial).property)
  rw [same]
  simp only [candidate279Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_23" _ _ q offset outside]
#axiomsClean candidate279_frame_run

theorem candidate280_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate280.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_24" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate280Execution M initial).val := Option.some.inj (executed.symm.trans (candidate280Execution M initial).property)
  rw [same]
  simp only [candidate280Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_24" _ _ q offset outside]
#axiomsClean candidate280_frame_run

theorem candidate281_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate281.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_25" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate281Execution M initial).val := Option.some.inj (executed.symm.trans (candidate281Execution M initial).property)
  rw [same]
  simp only [candidate281Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_25" _ _ q offset outside]
#axiomsClean candidate281_frame_run

theorem candidate282_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate282.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_26" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate282Execution M initial).val := Option.some.inj (executed.symm.trans (candidate282Execution M initial).property)
  rw [same]
  simp only [candidate282Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_26" _ _ q offset outside]
#axiomsClean candidate282_frame_run

theorem candidate283_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate283.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_27" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate283Execution M initial).val := Option.some.inj (executed.symm.trans (candidate283Execution M initial).property)
  rw [same]
  simp only [candidate283Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_27" _ _ q offset outside]
#axiomsClean candidate283_frame_run

theorem candidate284_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate284.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_28" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate284Execution M initial).val := Option.some.inj (executed.symm.trans (candidate284Execution M initial).property)
  rw [same]
  simp only [candidate284Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_28" _ _ q offset outside]
#axiomsClean candidate284_frame_run

theorem candidate285_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate285.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_29" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate285Execution M initial).val := Option.some.inj (executed.symm.trans (candidate285Execution M initial).property)
  rw [same]
  simp only [candidate285Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_29" _ _ q offset outside]
#axiomsClean candidate285_frame_run

theorem candidate286_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate286.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_30" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate286Execution M initial).val := Option.some.inj (executed.symm.trans (candidate286Execution M initial).property)
  rw [same]
  simp only [candidate286Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_30" _ _ q offset outside]
#axiomsClean candidate286_frame_run

theorem candidate287_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate287.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vaddcdiv_31" ∨ 512≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate287Execution M initial).val := Option.some.inj (executed.symm.trans (candidate287Execution M initial).property)
  rw [same]
  simp only [candidate287Execution]
  rw [dense_frame 512 "candidate_vaddcdiv_31" _ _ q offset outside]
#axiomsClean candidate287_frame_run

theorem candidate288_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate288.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"candidate_vstack" ∨ 16384≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate288Execution M initial).val := Option.some.inj (executed.symm.trans (candidate288Execution M initial).property)
  rw [same]
  simp only [candidate288Execution]
  rw [dense_frame 16384 "candidate_vstack" _ _ q offset outside]
#axiomsClean candidate288_frame_run

theorem candidate289_frame_run {α : Type} [Inhabited α] (M : Algebra α) (initial final : State α)
    (executed : run (model M) candidate289.surfaceBody initial=some final)
    (q : RegionName) (offset : Nat) (outside : q≠"out" ∨ 16384≤offset) :
    final.mem q offset=initial.mem q offset := by
  have same : final=(candidate289Execution M initial).val := Option.some.inj (executed.symm.trans (candidate289Execution M initial).property)
  rw [same]
  simp only [candidate289Execution]
  rw [dense_frame 16384 "out" _ _ q offset outside]
#axiomsClean candidate289_frame_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
