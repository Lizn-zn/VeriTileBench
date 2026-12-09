import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalTraceFrames
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateTraceFrames
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Pairs
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem original_read {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : OriginalTrace M initial) (producer : Fin 290) (stopIndex offset : Nat)
    (lower : producer.val+1≤stopIndex) (upper : stopIndex≤290) :
    (t.states stopIndex).mem (originalDest producer) offset=
      (t.states (producer.val+1)).mem (originalDest producer) offset :=
  Intervals.read_after_writer t.states originalDest originalSize original_unique
    (original_step_frame M initial t) producer stopIndex offset lower upper
#axiomsClean original_read

theorem original_parameter0_before {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : OriginalTrace M initial) (stopIndex offset : Nat) (upper : stopIndex≤290) :
    (t.states stopIndex).mem "parameter0" offset=initial.mem "parameter0" offset := by
  rw [Intervals.input_before t.states originalDest originalSize (original_step_frame M initial t)
    "parameter0" original_parameter0_untouched stopIndex offset upper,t.zero]
#axiomsClean original_parameter0_before

theorem original_input0_before {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : OriginalTrace M initial) (stopIndex offset : Nat) (upper : stopIndex≤290) :
    (t.states stopIndex).mem "input0" offset=initial.mem "input0" offset := by
  rw [Intervals.input_before t.states originalDest originalSize (original_step_frame M initial t)
    "input0" original_input0_untouched stopIndex offset upper,t.zero]
#axiomsClean original_input0_before

theorem candidate_read {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : CandidateTrace M initial) (producer : Fin 290) (stopIndex offset : Nat)
    (lower : producer.val+1≤stopIndex) (upper : stopIndex≤290) :
    (t.states stopIndex).mem (candidateDest producer) offset=
      (t.states (producer.val+1)).mem (candidateDest producer) offset :=
  Intervals.read_after_writer t.states candidateDest candidateSize candidate_unique
    (candidate_step_frame M initial t) producer stopIndex offset lower upper
#axiomsClean candidate_read

theorem candidate_parameter0_before {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : CandidateTrace M initial) (stopIndex offset : Nat) (upper : stopIndex≤290) :
    (t.states stopIndex).mem "parameter0" offset=initial.mem "parameter0" offset := by
  rw [Intervals.input_before t.states candidateDest candidateSize (candidate_step_frame M initial t)
    "parameter0" candidate_parameter0_untouched stopIndex offset upper,t.zero]
#axiomsClean candidate_parameter0_before

theorem candidate_input0_before {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : CandidateTrace M initial) (stopIndex offset : Nat) (upper : stopIndex≤290) :
    (t.states stopIndex).mem "input0" offset=initial.mem "input0" offset := by
  rw [Intervals.input_before t.states candidateDest candidateSize (candidate_step_frame M initial t)
    "input0" candidate_input0_untouched stopIndex offset upper,t.zero]
#axiomsClean candidate_input0_before

theorem outputs_equal {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (left : OriginalTrace M initial) (right : CandidateTrace M initial) (i : Fin 16384) :
    (left.states 290).mem "out" i.val=(right.states 290).mem "out" i.val := by
  have d0_0 : ∀ i : Fin 16384, (left.states 0).mem "input0" i.val=(right.states 0).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 0 i.val (by decide),
      candidate_input0_before M initial right 0 i.val (by decide)]
  have v0 : ∀ i : Fin 512, (left.states 1).mem "vto_copy" i.val=(right.states 1).mem "candidate_vto_copy" i.val := by
    intro i
    exact pair0_same_run M (left.states 0) (right.states 0) (left.states 1) (right.states 1)
      (left.step (0 : Fin 290)) (right.step (0 : Fin 290)) d0_0 i
  have d1_0 : ∀ i : Fin 16384, (left.states 1).mem "parameter0" i.val=(right.states 32).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 1 i.val (by decide),
      candidate_parameter0_before M initial right 32 i.val (by decide)]
  have v1 : ∀ i : Fin 512, (left.states 2).mem "vmul" i.val=(right.states 33).mem "candidate_vmul" i.val := by
    intro i
    exact pair1_same_run M (left.states 1) (right.states 32) (left.states 2) (right.states 33)
      (left.step (1 : Fin 290)) (right.step (32 : Fin 290)) d1_0 i
  have d2_0 : ∀ i : Fin 512, (left.states 2).mem "vto_copy" i.val=(right.states 64).mem "candidate_vto_copy" i.val := by
    intro i
    have lf := original_read M initial left (0 : Fin 290) 2 i.val (by decide) (by decide)
    change (left.states 2).mem "vto_copy" i.val=(left.states 1).mem "vto_copy" i.val at lf
    have rf := candidate_read M initial right (0 : Fin 290) 64 i.val (by decide) (by decide)
    change (right.states 64).mem "candidate_vto_copy" i.val=(right.states 1).mem "candidate_vto_copy" i.val at rf
    exact lf.trans ((v0 i).trans rf.symm)
  have v2 : ∀ i : Fin 512, (left.states 3).mem "vlerp" i.val=(right.states 65).mem "candidate_vlerp" i.val := by
    intro i
    exact pair2_same_run M (left.states 2) (right.states 64) (left.states 3) (right.states 65)
      (left.step (2 : Fin 290)) (right.step (64 : Fin 290)) d2_0 i
  have v3 : ∀ i : Fin 512, (left.states 4).mem "vmul_1" i.val=(right.states 97).mem "candidate_vmul_32" i.val := by
    intro i
    exact pair3_same_run M (left.states 3) (right.states 96) (left.states 4) (right.states 97)
      (left.step (3 : Fin 290)) (right.step (96 : Fin 290))  i
  have d4_0 : ∀ i : Fin 512, (left.states 4).mem "vmul_1" i.val=(right.states 128).mem "candidate_vmul_32" i.val := by
    intro i
    have lf := original_read M initial left (3 : Fin 290) 4 i.val (by decide) (by decide)
    change (left.states 4).mem "vmul_1" i.val=(left.states 4).mem "vmul_1" i.val at lf
    have rf := candidate_read M initial right (96 : Fin 290) 128 i.val (by decide) (by decide)
    change (right.states 128).mem "candidate_vmul_32" i.val=(right.states 97).mem "candidate_vmul_32" i.val at rf
    exact lf.trans ((v3 i).trans rf.symm)
  have d4_1 : ∀ i : Fin 512, (left.states 4).mem "vto_copy" i.val=(right.states 128).mem "candidate_vto_copy" i.val := by
    intro i
    have lf := original_read M initial left (0 : Fin 290) 4 i.val (by decide) (by decide)
    change (left.states 4).mem "vto_copy" i.val=(left.states 1).mem "vto_copy" i.val at lf
    have rf := candidate_read M initial right (0 : Fin 290) 128 i.val (by decide) (by decide)
    change (right.states 128).mem "candidate_vto_copy" i.val=(right.states 1).mem "candidate_vto_copy" i.val at rf
    exact lf.trans ((v0 i).trans rf.symm)
  have v4 : ∀ i : Fin 512, (left.states 5).mem "vaddcmul" i.val=(right.states 129).mem "candidate_vaddcmul" i.val := by
    intro i
    exact pair4_same_run M (left.states 4) (right.states 128) (left.states 5) (right.states 129)
      (left.step (4 : Fin 290)) (right.step (128 : Fin 290)) d4_0 d4_1 i
  have d5_0 : ∀ i : Fin 512, (left.states 5).mem "vaddcmul" i.val=(right.states 160).mem "candidate_vaddcmul" i.val := by
    intro i
    have lf := original_read M initial left (4 : Fin 290) 5 i.val (by decide) (by decide)
    change (left.states 5).mem "vaddcmul" i.val=(left.states 5).mem "vaddcmul" i.val at lf
    have rf := candidate_read M initial right (128 : Fin 290) 160 i.val (by decide) (by decide)
    change (right.states 160).mem "candidate_vaddcmul" i.val=(right.states 129).mem "candidate_vaddcmul" i.val at rf
    exact lf.trans ((v4 i).trans rf.symm)
  have v5 : ∀ i : Fin 512, (left.states 6).mem "vsqrt" i.val=(right.states 161).mem "candidate_vsqrt" i.val := by
    intro i
    exact pair5_same_run M (left.states 5) (right.states 160) (left.states 6) (right.states 161)
      (left.step (5 : Fin 290)) (right.step (160 : Fin 290)) d5_0 i
  have d6_0 : ∀ i : Fin 512, (left.states 6).mem "vsqrt" i.val=(right.states 192).mem "candidate_vsqrt" i.val := by
    intro i
    have lf := original_read M initial left (5 : Fin 290) 6 i.val (by decide) (by decide)
    change (left.states 6).mem "vsqrt" i.val=(left.states 6).mem "vsqrt" i.val at lf
    have rf := candidate_read M initial right (160 : Fin 290) 192 i.val (by decide) (by decide)
    change (right.states 192).mem "candidate_vsqrt" i.val=(right.states 161).mem "candidate_vsqrt" i.val at rf
    exact lf.trans ((v5 i).trans rf.symm)
  have v6 : ∀ i : Fin 512, (left.states 7).mem "vdiv" i.val=(right.states 193).mem "candidate_vdiv" i.val := by
    intro i
    exact pair6_same_run M (left.states 6) (right.states 192) (left.states 7) (right.states 193)
      (left.step (6 : Fin 290)) (right.step (192 : Fin 290)) d6_0 i
  have d7_0 : ∀ i : Fin 512, (left.states 7).mem "vdiv" i.val=(right.states 224).mem "candidate_vdiv" i.val := by
    intro i
    have lf := original_read M initial left (6 : Fin 290) 7 i.val (by decide) (by decide)
    change (left.states 7).mem "vdiv" i.val=(left.states 7).mem "vdiv" i.val at lf
    have rf := candidate_read M initial right (192 : Fin 290) 224 i.val (by decide) (by decide)
    change (right.states 224).mem "candidate_vdiv" i.val=(right.states 193).mem "candidate_vdiv" i.val at rf
    exact lf.trans ((v6 i).trans rf.symm)
  have v7 : ∀ i : Fin 512, (left.states 8).mem "vadd" i.val=(right.states 225).mem "candidate_vadd" i.val := by
    intro i
    exact pair7_same_run M (left.states 7) (right.states 224) (left.states 8) (right.states 225)
      (left.step (7 : Fin 290)) (right.step (224 : Fin 290)) d7_0 i
  have d8_0 : ∀ i : Fin 512, (left.states 8).mem "vmul" i.val=(right.states 256).mem "candidate_vmul" i.val := by
    intro i
    have lf := original_read M initial left (1 : Fin 290) 8 i.val (by decide) (by decide)
    change (left.states 8).mem "vmul" i.val=(left.states 2).mem "vmul" i.val at lf
    have rf := candidate_read M initial right (32 : Fin 290) 256 i.val (by decide) (by decide)
    change (right.states 256).mem "candidate_vmul" i.val=(right.states 33).mem "candidate_vmul" i.val at rf
    exact lf.trans ((v1 i).trans rf.symm)
  have d8_1 : ∀ i : Fin 512, (left.states 8).mem "vlerp" i.val=(right.states 256).mem "candidate_vlerp" i.val := by
    intro i
    have lf := original_read M initial left (2 : Fin 290) 8 i.val (by decide) (by decide)
    change (left.states 8).mem "vlerp" i.val=(left.states 3).mem "vlerp" i.val at lf
    have rf := candidate_read M initial right (64 : Fin 290) 256 i.val (by decide) (by decide)
    change (right.states 256).mem "candidate_vlerp" i.val=(right.states 65).mem "candidate_vlerp" i.val at rf
    exact lf.trans ((v2 i).trans rf.symm)
  have d8_2 : ∀ i : Fin 512, (left.states 8).mem "vadd" i.val=(right.states 256).mem "candidate_vadd" i.val := by
    intro i
    have lf := original_read M initial left (7 : Fin 290) 8 i.val (by decide) (by decide)
    change (left.states 8).mem "vadd" i.val=(left.states 8).mem "vadd" i.val at lf
    have rf := candidate_read M initial right (224 : Fin 290) 256 i.val (by decide) (by decide)
    change (right.states 256).mem "candidate_vadd" i.val=(right.states 225).mem "candidate_vadd" i.val at rf
    exact lf.trans ((v7 i).trans rf.symm)
  have v8 : ∀ i : Fin 512, (left.states 9).mem "vaddcdiv" i.val=(right.states 257).mem "candidate_vaddcdiv" i.val := by
    intro i
    exact pair8_same_run M (left.states 8) (right.states 256) (left.states 9) (right.states 257)
      (left.step (8 : Fin 290)) (right.step (256 : Fin 290)) d8_0 d8_1 d8_2 i
  have d9_0 : ∀ i : Fin 16384, (left.states 9).mem "input0" i.val=(right.states 1).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 9 i.val (by decide),
      candidate_input0_before M initial right 1 i.val (by decide)]
  have v9 : ∀ i : Fin 512, (left.states 10).mem "vto_copy_1" i.val=(right.states 2).mem "candidate_vto_copy_1" i.val := by
    intro i
    exact pair9_same_run M (left.states 9) (right.states 1) (left.states 10) (right.states 2)
      (left.step (9 : Fin 290)) (right.step (1 : Fin 290)) d9_0 i
  have d10_0 : ∀ i : Fin 16384, (left.states 10).mem "parameter0" i.val=(right.states 33).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 10 i.val (by decide),
      candidate_parameter0_before M initial right 33 i.val (by decide)]
  have v10 : ∀ i : Fin 512, (left.states 11).mem "vmul_2" i.val=(right.states 34).mem "candidate_vmul_1" i.val := by
    intro i
    exact pair10_same_run M (left.states 10) (right.states 33) (left.states 11) (right.states 34)
      (left.step (10 : Fin 290)) (right.step (33 : Fin 290)) d10_0 i
  have d11_0 : ∀ i : Fin 512, (left.states 11).mem "vto_copy_1" i.val=(right.states 65).mem "candidate_vto_copy_1" i.val := by
    intro i
    have lf := original_read M initial left (9 : Fin 290) 11 i.val (by decide) (by decide)
    change (left.states 11).mem "vto_copy_1" i.val=(left.states 10).mem "vto_copy_1" i.val at lf
    have rf := candidate_read M initial right (1 : Fin 290) 65 i.val (by decide) (by decide)
    change (right.states 65).mem "candidate_vto_copy_1" i.val=(right.states 2).mem "candidate_vto_copy_1" i.val at rf
    exact lf.trans ((v9 i).trans rf.symm)
  have v11 : ∀ i : Fin 512, (left.states 12).mem "vlerp_1" i.val=(right.states 66).mem "candidate_vlerp_1" i.val := by
    intro i
    exact pair11_same_run M (left.states 11) (right.states 65) (left.states 12) (right.states 66)
      (left.step (11 : Fin 290)) (right.step (65 : Fin 290)) d11_0 i
  have v12 : ∀ i : Fin 512, (left.states 13).mem "vmul_3" i.val=(right.states 98).mem "candidate_vmul_33" i.val := by
    intro i
    exact pair12_same_run M (left.states 12) (right.states 97) (left.states 13) (right.states 98)
      (left.step (12 : Fin 290)) (right.step (97 : Fin 290))  i
  have d13_0 : ∀ i : Fin 512, (left.states 13).mem "vmul_3" i.val=(right.states 129).mem "candidate_vmul_33" i.val := by
    intro i
    have lf := original_read M initial left (12 : Fin 290) 13 i.val (by decide) (by decide)
    change (left.states 13).mem "vmul_3" i.val=(left.states 13).mem "vmul_3" i.val at lf
    have rf := candidate_read M initial right (97 : Fin 290) 129 i.val (by decide) (by decide)
    change (right.states 129).mem "candidate_vmul_33" i.val=(right.states 98).mem "candidate_vmul_33" i.val at rf
    exact lf.trans ((v12 i).trans rf.symm)
  have d13_1 : ∀ i : Fin 512, (left.states 13).mem "vto_copy_1" i.val=(right.states 129).mem "candidate_vto_copy_1" i.val := by
    intro i
    have lf := original_read M initial left (9 : Fin 290) 13 i.val (by decide) (by decide)
    change (left.states 13).mem "vto_copy_1" i.val=(left.states 10).mem "vto_copy_1" i.val at lf
    have rf := candidate_read M initial right (1 : Fin 290) 129 i.val (by decide) (by decide)
    change (right.states 129).mem "candidate_vto_copy_1" i.val=(right.states 2).mem "candidate_vto_copy_1" i.val at rf
    exact lf.trans ((v9 i).trans rf.symm)
  have v13 : ∀ i : Fin 512, (left.states 14).mem "vaddcmul_1" i.val=(right.states 130).mem "candidate_vaddcmul_1" i.val := by
    intro i
    exact pair13_same_run M (left.states 13) (right.states 129) (left.states 14) (right.states 130)
      (left.step (13 : Fin 290)) (right.step (129 : Fin 290)) d13_0 d13_1 i
  have d14_0 : ∀ i : Fin 512, (left.states 14).mem "vaddcmul_1" i.val=(right.states 161).mem "candidate_vaddcmul_1" i.val := by
    intro i
    have lf := original_read M initial left (13 : Fin 290) 14 i.val (by decide) (by decide)
    change (left.states 14).mem "vaddcmul_1" i.val=(left.states 14).mem "vaddcmul_1" i.val at lf
    have rf := candidate_read M initial right (129 : Fin 290) 161 i.val (by decide) (by decide)
    change (right.states 161).mem "candidate_vaddcmul_1" i.val=(right.states 130).mem "candidate_vaddcmul_1" i.val at rf
    exact lf.trans ((v13 i).trans rf.symm)
  have v14 : ∀ i : Fin 512, (left.states 15).mem "vsqrt_1" i.val=(right.states 162).mem "candidate_vsqrt_1" i.val := by
    intro i
    exact pair14_same_run M (left.states 14) (right.states 161) (left.states 15) (right.states 162)
      (left.step (14 : Fin 290)) (right.step (161 : Fin 290)) d14_0 i
  have d15_0 : ∀ i : Fin 512, (left.states 15).mem "vsqrt_1" i.val=(right.states 193).mem "candidate_vsqrt_1" i.val := by
    intro i
    have lf := original_read M initial left (14 : Fin 290) 15 i.val (by decide) (by decide)
    change (left.states 15).mem "vsqrt_1" i.val=(left.states 15).mem "vsqrt_1" i.val at lf
    have rf := candidate_read M initial right (161 : Fin 290) 193 i.val (by decide) (by decide)
    change (right.states 193).mem "candidate_vsqrt_1" i.val=(right.states 162).mem "candidate_vsqrt_1" i.val at rf
    exact lf.trans ((v14 i).trans rf.symm)
  have v15 : ∀ i : Fin 512, (left.states 16).mem "vdiv_1" i.val=(right.states 194).mem "candidate_vdiv_1" i.val := by
    intro i
    exact pair15_same_run M (left.states 15) (right.states 193) (left.states 16) (right.states 194)
      (left.step (15 : Fin 290)) (right.step (193 : Fin 290)) d15_0 i
  have d16_0 : ∀ i : Fin 512, (left.states 16).mem "vdiv_1" i.val=(right.states 225).mem "candidate_vdiv_1" i.val := by
    intro i
    have lf := original_read M initial left (15 : Fin 290) 16 i.val (by decide) (by decide)
    change (left.states 16).mem "vdiv_1" i.val=(left.states 16).mem "vdiv_1" i.val at lf
    have rf := candidate_read M initial right (193 : Fin 290) 225 i.val (by decide) (by decide)
    change (right.states 225).mem "candidate_vdiv_1" i.val=(right.states 194).mem "candidate_vdiv_1" i.val at rf
    exact lf.trans ((v15 i).trans rf.symm)
  have v16 : ∀ i : Fin 512, (left.states 17).mem "vadd_1" i.val=(right.states 226).mem "candidate_vadd_1" i.val := by
    intro i
    exact pair16_same_run M (left.states 16) (right.states 225) (left.states 17) (right.states 226)
      (left.step (16 : Fin 290)) (right.step (225 : Fin 290)) d16_0 i
  have d17_0 : ∀ i : Fin 512, (left.states 17).mem "vmul_2" i.val=(right.states 257).mem "candidate_vmul_1" i.val := by
    intro i
    have lf := original_read M initial left (10 : Fin 290) 17 i.val (by decide) (by decide)
    change (left.states 17).mem "vmul_2" i.val=(left.states 11).mem "vmul_2" i.val at lf
    have rf := candidate_read M initial right (33 : Fin 290) 257 i.val (by decide) (by decide)
    change (right.states 257).mem "candidate_vmul_1" i.val=(right.states 34).mem "candidate_vmul_1" i.val at rf
    exact lf.trans ((v10 i).trans rf.symm)
  have d17_1 : ∀ i : Fin 512, (left.states 17).mem "vlerp_1" i.val=(right.states 257).mem "candidate_vlerp_1" i.val := by
    intro i
    have lf := original_read M initial left (11 : Fin 290) 17 i.val (by decide) (by decide)
    change (left.states 17).mem "vlerp_1" i.val=(left.states 12).mem "vlerp_1" i.val at lf
    have rf := candidate_read M initial right (65 : Fin 290) 257 i.val (by decide) (by decide)
    change (right.states 257).mem "candidate_vlerp_1" i.val=(right.states 66).mem "candidate_vlerp_1" i.val at rf
    exact lf.trans ((v11 i).trans rf.symm)
  have d17_2 : ∀ i : Fin 512, (left.states 17).mem "vadd_1" i.val=(right.states 257).mem "candidate_vadd_1" i.val := by
    intro i
    have lf := original_read M initial left (16 : Fin 290) 17 i.val (by decide) (by decide)
    change (left.states 17).mem "vadd_1" i.val=(left.states 17).mem "vadd_1" i.val at lf
    have rf := candidate_read M initial right (225 : Fin 290) 257 i.val (by decide) (by decide)
    change (right.states 257).mem "candidate_vadd_1" i.val=(right.states 226).mem "candidate_vadd_1" i.val at rf
    exact lf.trans ((v16 i).trans rf.symm)
  have v17 : ∀ i : Fin 512, (left.states 18).mem "vaddcdiv_1" i.val=(right.states 258).mem "candidate_vaddcdiv_1" i.val := by
    intro i
    exact pair17_same_run M (left.states 17) (right.states 257) (left.states 18) (right.states 258)
      (left.step (17 : Fin 290)) (right.step (257 : Fin 290)) d17_0 d17_1 d17_2 i
  have d18_0 : ∀ i : Fin 16384, (left.states 18).mem "input0" i.val=(right.states 2).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 18 i.val (by decide),
      candidate_input0_before M initial right 2 i.val (by decide)]
  have v18 : ∀ i : Fin 512, (left.states 19).mem "vto_copy_2" i.val=(right.states 3).mem "candidate_vto_copy_2" i.val := by
    intro i
    exact pair18_same_run M (left.states 18) (right.states 2) (left.states 19) (right.states 3)
      (left.step (18 : Fin 290)) (right.step (2 : Fin 290)) d18_0 i
  have d19_0 : ∀ i : Fin 16384, (left.states 19).mem "parameter0" i.val=(right.states 34).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 19 i.val (by decide),
      candidate_parameter0_before M initial right 34 i.val (by decide)]
  have v19 : ∀ i : Fin 512, (left.states 20).mem "vmul_4" i.val=(right.states 35).mem "candidate_vmul_2" i.val := by
    intro i
    exact pair19_same_run M (left.states 19) (right.states 34) (left.states 20) (right.states 35)
      (left.step (19 : Fin 290)) (right.step (34 : Fin 290)) d19_0 i
  have d20_0 : ∀ i : Fin 512, (left.states 20).mem "vto_copy_2" i.val=(right.states 66).mem "candidate_vto_copy_2" i.val := by
    intro i
    have lf := original_read M initial left (18 : Fin 290) 20 i.val (by decide) (by decide)
    change (left.states 20).mem "vto_copy_2" i.val=(left.states 19).mem "vto_copy_2" i.val at lf
    have rf := candidate_read M initial right (2 : Fin 290) 66 i.val (by decide) (by decide)
    change (right.states 66).mem "candidate_vto_copy_2" i.val=(right.states 3).mem "candidate_vto_copy_2" i.val at rf
    exact lf.trans ((v18 i).trans rf.symm)
  have v20 : ∀ i : Fin 512, (left.states 21).mem "vlerp_2" i.val=(right.states 67).mem "candidate_vlerp_2" i.val := by
    intro i
    exact pair20_same_run M (left.states 20) (right.states 66) (left.states 21) (right.states 67)
      (left.step (20 : Fin 290)) (right.step (66 : Fin 290)) d20_0 i
  have v21 : ∀ i : Fin 512, (left.states 22).mem "vmul_5" i.val=(right.states 99).mem "candidate_vmul_34" i.val := by
    intro i
    exact pair21_same_run M (left.states 21) (right.states 98) (left.states 22) (right.states 99)
      (left.step (21 : Fin 290)) (right.step (98 : Fin 290))  i
  have d22_0 : ∀ i : Fin 512, (left.states 22).mem "vmul_5" i.val=(right.states 130).mem "candidate_vmul_34" i.val := by
    intro i
    have lf := original_read M initial left (21 : Fin 290) 22 i.val (by decide) (by decide)
    change (left.states 22).mem "vmul_5" i.val=(left.states 22).mem "vmul_5" i.val at lf
    have rf := candidate_read M initial right (98 : Fin 290) 130 i.val (by decide) (by decide)
    change (right.states 130).mem "candidate_vmul_34" i.val=(right.states 99).mem "candidate_vmul_34" i.val at rf
    exact lf.trans ((v21 i).trans rf.symm)
  have d22_1 : ∀ i : Fin 512, (left.states 22).mem "vto_copy_2" i.val=(right.states 130).mem "candidate_vto_copy_2" i.val := by
    intro i
    have lf := original_read M initial left (18 : Fin 290) 22 i.val (by decide) (by decide)
    change (left.states 22).mem "vto_copy_2" i.val=(left.states 19).mem "vto_copy_2" i.val at lf
    have rf := candidate_read M initial right (2 : Fin 290) 130 i.val (by decide) (by decide)
    change (right.states 130).mem "candidate_vto_copy_2" i.val=(right.states 3).mem "candidate_vto_copy_2" i.val at rf
    exact lf.trans ((v18 i).trans rf.symm)
  have v22 : ∀ i : Fin 512, (left.states 23).mem "vaddcmul_2" i.val=(right.states 131).mem "candidate_vaddcmul_2" i.val := by
    intro i
    exact pair22_same_run M (left.states 22) (right.states 130) (left.states 23) (right.states 131)
      (left.step (22 : Fin 290)) (right.step (130 : Fin 290)) d22_0 d22_1 i
  have d23_0 : ∀ i : Fin 512, (left.states 23).mem "vaddcmul_2" i.val=(right.states 162).mem "candidate_vaddcmul_2" i.val := by
    intro i
    have lf := original_read M initial left (22 : Fin 290) 23 i.val (by decide) (by decide)
    change (left.states 23).mem "vaddcmul_2" i.val=(left.states 23).mem "vaddcmul_2" i.val at lf
    have rf := candidate_read M initial right (130 : Fin 290) 162 i.val (by decide) (by decide)
    change (right.states 162).mem "candidate_vaddcmul_2" i.val=(right.states 131).mem "candidate_vaddcmul_2" i.val at rf
    exact lf.trans ((v22 i).trans rf.symm)
  have v23 : ∀ i : Fin 512, (left.states 24).mem "vsqrt_2" i.val=(right.states 163).mem "candidate_vsqrt_2" i.val := by
    intro i
    exact pair23_same_run M (left.states 23) (right.states 162) (left.states 24) (right.states 163)
      (left.step (23 : Fin 290)) (right.step (162 : Fin 290)) d23_0 i
  have d24_0 : ∀ i : Fin 512, (left.states 24).mem "vsqrt_2" i.val=(right.states 194).mem "candidate_vsqrt_2" i.val := by
    intro i
    have lf := original_read M initial left (23 : Fin 290) 24 i.val (by decide) (by decide)
    change (left.states 24).mem "vsqrt_2" i.val=(left.states 24).mem "vsqrt_2" i.val at lf
    have rf := candidate_read M initial right (162 : Fin 290) 194 i.val (by decide) (by decide)
    change (right.states 194).mem "candidate_vsqrt_2" i.val=(right.states 163).mem "candidate_vsqrt_2" i.val at rf
    exact lf.trans ((v23 i).trans rf.symm)
  have v24 : ∀ i : Fin 512, (left.states 25).mem "vdiv_2" i.val=(right.states 195).mem "candidate_vdiv_2" i.val := by
    intro i
    exact pair24_same_run M (left.states 24) (right.states 194) (left.states 25) (right.states 195)
      (left.step (24 : Fin 290)) (right.step (194 : Fin 290)) d24_0 i
  have d25_0 : ∀ i : Fin 512, (left.states 25).mem "vdiv_2" i.val=(right.states 226).mem "candidate_vdiv_2" i.val := by
    intro i
    have lf := original_read M initial left (24 : Fin 290) 25 i.val (by decide) (by decide)
    change (left.states 25).mem "vdiv_2" i.val=(left.states 25).mem "vdiv_2" i.val at lf
    have rf := candidate_read M initial right (194 : Fin 290) 226 i.val (by decide) (by decide)
    change (right.states 226).mem "candidate_vdiv_2" i.val=(right.states 195).mem "candidate_vdiv_2" i.val at rf
    exact lf.trans ((v24 i).trans rf.symm)
  have v25 : ∀ i : Fin 512, (left.states 26).mem "vadd_2" i.val=(right.states 227).mem "candidate_vadd_2" i.val := by
    intro i
    exact pair25_same_run M (left.states 25) (right.states 226) (left.states 26) (right.states 227)
      (left.step (25 : Fin 290)) (right.step (226 : Fin 290)) d25_0 i
  have d26_0 : ∀ i : Fin 512, (left.states 26).mem "vmul_4" i.val=(right.states 258).mem "candidate_vmul_2" i.val := by
    intro i
    have lf := original_read M initial left (19 : Fin 290) 26 i.val (by decide) (by decide)
    change (left.states 26).mem "vmul_4" i.val=(left.states 20).mem "vmul_4" i.val at lf
    have rf := candidate_read M initial right (34 : Fin 290) 258 i.val (by decide) (by decide)
    change (right.states 258).mem "candidate_vmul_2" i.val=(right.states 35).mem "candidate_vmul_2" i.val at rf
    exact lf.trans ((v19 i).trans rf.symm)
  have d26_1 : ∀ i : Fin 512, (left.states 26).mem "vlerp_2" i.val=(right.states 258).mem "candidate_vlerp_2" i.val := by
    intro i
    have lf := original_read M initial left (20 : Fin 290) 26 i.val (by decide) (by decide)
    change (left.states 26).mem "vlerp_2" i.val=(left.states 21).mem "vlerp_2" i.val at lf
    have rf := candidate_read M initial right (66 : Fin 290) 258 i.val (by decide) (by decide)
    change (right.states 258).mem "candidate_vlerp_2" i.val=(right.states 67).mem "candidate_vlerp_2" i.val at rf
    exact lf.trans ((v20 i).trans rf.symm)
  have d26_2 : ∀ i : Fin 512, (left.states 26).mem "vadd_2" i.val=(right.states 258).mem "candidate_vadd_2" i.val := by
    intro i
    have lf := original_read M initial left (25 : Fin 290) 26 i.val (by decide) (by decide)
    change (left.states 26).mem "vadd_2" i.val=(left.states 26).mem "vadd_2" i.val at lf
    have rf := candidate_read M initial right (226 : Fin 290) 258 i.val (by decide) (by decide)
    change (right.states 258).mem "candidate_vadd_2" i.val=(right.states 227).mem "candidate_vadd_2" i.val at rf
    exact lf.trans ((v25 i).trans rf.symm)
  have v26 : ∀ i : Fin 512, (left.states 27).mem "vaddcdiv_2" i.val=(right.states 259).mem "candidate_vaddcdiv_2" i.val := by
    intro i
    exact pair26_same_run M (left.states 26) (right.states 258) (left.states 27) (right.states 259)
      (left.step (26 : Fin 290)) (right.step (258 : Fin 290)) d26_0 d26_1 d26_2 i
  have d27_0 : ∀ i : Fin 16384, (left.states 27).mem "input0" i.val=(right.states 3).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 27 i.val (by decide),
      candidate_input0_before M initial right 3 i.val (by decide)]
  have v27 : ∀ i : Fin 512, (left.states 28).mem "vto_copy_3" i.val=(right.states 4).mem "candidate_vto_copy_3" i.val := by
    intro i
    exact pair27_same_run M (left.states 27) (right.states 3) (left.states 28) (right.states 4)
      (left.step (27 : Fin 290)) (right.step (3 : Fin 290)) d27_0 i
  have d28_0 : ∀ i : Fin 16384, (left.states 28).mem "parameter0" i.val=(right.states 35).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 28 i.val (by decide),
      candidate_parameter0_before M initial right 35 i.val (by decide)]
  have v28 : ∀ i : Fin 512, (left.states 29).mem "vmul_6" i.val=(right.states 36).mem "candidate_vmul_3" i.val := by
    intro i
    exact pair28_same_run M (left.states 28) (right.states 35) (left.states 29) (right.states 36)
      (left.step (28 : Fin 290)) (right.step (35 : Fin 290)) d28_0 i
  have d29_0 : ∀ i : Fin 512, (left.states 29).mem "vto_copy_3" i.val=(right.states 67).mem "candidate_vto_copy_3" i.val := by
    intro i
    have lf := original_read M initial left (27 : Fin 290) 29 i.val (by decide) (by decide)
    change (left.states 29).mem "vto_copy_3" i.val=(left.states 28).mem "vto_copy_3" i.val at lf
    have rf := candidate_read M initial right (3 : Fin 290) 67 i.val (by decide) (by decide)
    change (right.states 67).mem "candidate_vto_copy_3" i.val=(right.states 4).mem "candidate_vto_copy_3" i.val at rf
    exact lf.trans ((v27 i).trans rf.symm)
  have v29 : ∀ i : Fin 512, (left.states 30).mem "vlerp_3" i.val=(right.states 68).mem "candidate_vlerp_3" i.val := by
    intro i
    exact pair29_same_run M (left.states 29) (right.states 67) (left.states 30) (right.states 68)
      (left.step (29 : Fin 290)) (right.step (67 : Fin 290)) d29_0 i
  have v30 : ∀ i : Fin 512, (left.states 31).mem "vmul_7" i.val=(right.states 100).mem "candidate_vmul_35" i.val := by
    intro i
    exact pair30_same_run M (left.states 30) (right.states 99) (left.states 31) (right.states 100)
      (left.step (30 : Fin 290)) (right.step (99 : Fin 290))  i
  have d31_0 : ∀ i : Fin 512, (left.states 31).mem "vmul_7" i.val=(right.states 131).mem "candidate_vmul_35" i.val := by
    intro i
    have lf := original_read M initial left (30 : Fin 290) 31 i.val (by decide) (by decide)
    change (left.states 31).mem "vmul_7" i.val=(left.states 31).mem "vmul_7" i.val at lf
    have rf := candidate_read M initial right (99 : Fin 290) 131 i.val (by decide) (by decide)
    change (right.states 131).mem "candidate_vmul_35" i.val=(right.states 100).mem "candidate_vmul_35" i.val at rf
    exact lf.trans ((v30 i).trans rf.symm)
  have d31_1 : ∀ i : Fin 512, (left.states 31).mem "vto_copy_3" i.val=(right.states 131).mem "candidate_vto_copy_3" i.val := by
    intro i
    have lf := original_read M initial left (27 : Fin 290) 31 i.val (by decide) (by decide)
    change (left.states 31).mem "vto_copy_3" i.val=(left.states 28).mem "vto_copy_3" i.val at lf
    have rf := candidate_read M initial right (3 : Fin 290) 131 i.val (by decide) (by decide)
    change (right.states 131).mem "candidate_vto_copy_3" i.val=(right.states 4).mem "candidate_vto_copy_3" i.val at rf
    exact lf.trans ((v27 i).trans rf.symm)
  have v31 : ∀ i : Fin 512, (left.states 32).mem "vaddcmul_3" i.val=(right.states 132).mem "candidate_vaddcmul_3" i.val := by
    intro i
    exact pair31_same_run M (left.states 31) (right.states 131) (left.states 32) (right.states 132)
      (left.step (31 : Fin 290)) (right.step (131 : Fin 290)) d31_0 d31_1 i
  have d32_0 : ∀ i : Fin 512, (left.states 32).mem "vaddcmul_3" i.val=(right.states 163).mem "candidate_vaddcmul_3" i.val := by
    intro i
    have lf := original_read M initial left (31 : Fin 290) 32 i.val (by decide) (by decide)
    change (left.states 32).mem "vaddcmul_3" i.val=(left.states 32).mem "vaddcmul_3" i.val at lf
    have rf := candidate_read M initial right (131 : Fin 290) 163 i.val (by decide) (by decide)
    change (right.states 163).mem "candidate_vaddcmul_3" i.val=(right.states 132).mem "candidate_vaddcmul_3" i.val at rf
    exact lf.trans ((v31 i).trans rf.symm)
  have v32 : ∀ i : Fin 512, (left.states 33).mem "vsqrt_3" i.val=(right.states 164).mem "candidate_vsqrt_3" i.val := by
    intro i
    exact pair32_same_run M (left.states 32) (right.states 163) (left.states 33) (right.states 164)
      (left.step (32 : Fin 290)) (right.step (163 : Fin 290)) d32_0 i
  have d33_0 : ∀ i : Fin 512, (left.states 33).mem "vsqrt_3" i.val=(right.states 195).mem "candidate_vsqrt_3" i.val := by
    intro i
    have lf := original_read M initial left (32 : Fin 290) 33 i.val (by decide) (by decide)
    change (left.states 33).mem "vsqrt_3" i.val=(left.states 33).mem "vsqrt_3" i.val at lf
    have rf := candidate_read M initial right (163 : Fin 290) 195 i.val (by decide) (by decide)
    change (right.states 195).mem "candidate_vsqrt_3" i.val=(right.states 164).mem "candidate_vsqrt_3" i.val at rf
    exact lf.trans ((v32 i).trans rf.symm)
  have v33 : ∀ i : Fin 512, (left.states 34).mem "vdiv_3" i.val=(right.states 196).mem "candidate_vdiv_3" i.val := by
    intro i
    exact pair33_same_run M (left.states 33) (right.states 195) (left.states 34) (right.states 196)
      (left.step (33 : Fin 290)) (right.step (195 : Fin 290)) d33_0 i
  have d34_0 : ∀ i : Fin 512, (left.states 34).mem "vdiv_3" i.val=(right.states 227).mem "candidate_vdiv_3" i.val := by
    intro i
    have lf := original_read M initial left (33 : Fin 290) 34 i.val (by decide) (by decide)
    change (left.states 34).mem "vdiv_3" i.val=(left.states 34).mem "vdiv_3" i.val at lf
    have rf := candidate_read M initial right (195 : Fin 290) 227 i.val (by decide) (by decide)
    change (right.states 227).mem "candidate_vdiv_3" i.val=(right.states 196).mem "candidate_vdiv_3" i.val at rf
    exact lf.trans ((v33 i).trans rf.symm)
  have v34 : ∀ i : Fin 512, (left.states 35).mem "vadd_3" i.val=(right.states 228).mem "candidate_vadd_3" i.val := by
    intro i
    exact pair34_same_run M (left.states 34) (right.states 227) (left.states 35) (right.states 228)
      (left.step (34 : Fin 290)) (right.step (227 : Fin 290)) d34_0 i
  have d35_0 : ∀ i : Fin 512, (left.states 35).mem "vmul_6" i.val=(right.states 259).mem "candidate_vmul_3" i.val := by
    intro i
    have lf := original_read M initial left (28 : Fin 290) 35 i.val (by decide) (by decide)
    change (left.states 35).mem "vmul_6" i.val=(left.states 29).mem "vmul_6" i.val at lf
    have rf := candidate_read M initial right (35 : Fin 290) 259 i.val (by decide) (by decide)
    change (right.states 259).mem "candidate_vmul_3" i.val=(right.states 36).mem "candidate_vmul_3" i.val at rf
    exact lf.trans ((v28 i).trans rf.symm)
  have d35_1 : ∀ i : Fin 512, (left.states 35).mem "vlerp_3" i.val=(right.states 259).mem "candidate_vlerp_3" i.val := by
    intro i
    have lf := original_read M initial left (29 : Fin 290) 35 i.val (by decide) (by decide)
    change (left.states 35).mem "vlerp_3" i.val=(left.states 30).mem "vlerp_3" i.val at lf
    have rf := candidate_read M initial right (67 : Fin 290) 259 i.val (by decide) (by decide)
    change (right.states 259).mem "candidate_vlerp_3" i.val=(right.states 68).mem "candidate_vlerp_3" i.val at rf
    exact lf.trans ((v29 i).trans rf.symm)
  have d35_2 : ∀ i : Fin 512, (left.states 35).mem "vadd_3" i.val=(right.states 259).mem "candidate_vadd_3" i.val := by
    intro i
    have lf := original_read M initial left (34 : Fin 290) 35 i.val (by decide) (by decide)
    change (left.states 35).mem "vadd_3" i.val=(left.states 35).mem "vadd_3" i.val at lf
    have rf := candidate_read M initial right (227 : Fin 290) 259 i.val (by decide) (by decide)
    change (right.states 259).mem "candidate_vadd_3" i.val=(right.states 228).mem "candidate_vadd_3" i.val at rf
    exact lf.trans ((v34 i).trans rf.symm)
  have v35 : ∀ i : Fin 512, (left.states 36).mem "vaddcdiv_3" i.val=(right.states 260).mem "candidate_vaddcdiv_3" i.val := by
    intro i
    exact pair35_same_run M (left.states 35) (right.states 259) (left.states 36) (right.states 260)
      (left.step (35 : Fin 290)) (right.step (259 : Fin 290)) d35_0 d35_1 d35_2 i
  have d36_0 : ∀ i : Fin 16384, (left.states 36).mem "input0" i.val=(right.states 4).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 36 i.val (by decide),
      candidate_input0_before M initial right 4 i.val (by decide)]
  have v36 : ∀ i : Fin 512, (left.states 37).mem "vto_copy_4" i.val=(right.states 5).mem "candidate_vto_copy_4" i.val := by
    intro i
    exact pair36_same_run M (left.states 36) (right.states 4) (left.states 37) (right.states 5)
      (left.step (36 : Fin 290)) (right.step (4 : Fin 290)) d36_0 i
  have d37_0 : ∀ i : Fin 16384, (left.states 37).mem "parameter0" i.val=(right.states 36).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 37 i.val (by decide),
      candidate_parameter0_before M initial right 36 i.val (by decide)]
  have v37 : ∀ i : Fin 512, (left.states 38).mem "vmul_8" i.val=(right.states 37).mem "candidate_vmul_4" i.val := by
    intro i
    exact pair37_same_run M (left.states 37) (right.states 36) (left.states 38) (right.states 37)
      (left.step (37 : Fin 290)) (right.step (36 : Fin 290)) d37_0 i
  have d38_0 : ∀ i : Fin 512, (left.states 38).mem "vto_copy_4" i.val=(right.states 68).mem "candidate_vto_copy_4" i.val := by
    intro i
    have lf := original_read M initial left (36 : Fin 290) 38 i.val (by decide) (by decide)
    change (left.states 38).mem "vto_copy_4" i.val=(left.states 37).mem "vto_copy_4" i.val at lf
    have rf := candidate_read M initial right (4 : Fin 290) 68 i.val (by decide) (by decide)
    change (right.states 68).mem "candidate_vto_copy_4" i.val=(right.states 5).mem "candidate_vto_copy_4" i.val at rf
    exact lf.trans ((v36 i).trans rf.symm)
  have v38 : ∀ i : Fin 512, (left.states 39).mem "vlerp_4" i.val=(right.states 69).mem "candidate_vlerp_4" i.val := by
    intro i
    exact pair38_same_run M (left.states 38) (right.states 68) (left.states 39) (right.states 69)
      (left.step (38 : Fin 290)) (right.step (68 : Fin 290)) d38_0 i
  have v39 : ∀ i : Fin 512, (left.states 40).mem "vmul_9" i.val=(right.states 101).mem "candidate_vmul_36" i.val := by
    intro i
    exact pair39_same_run M (left.states 39) (right.states 100) (left.states 40) (right.states 101)
      (left.step (39 : Fin 290)) (right.step (100 : Fin 290))  i
  have d40_0 : ∀ i : Fin 512, (left.states 40).mem "vmul_9" i.val=(right.states 132).mem "candidate_vmul_36" i.val := by
    intro i
    have lf := original_read M initial left (39 : Fin 290) 40 i.val (by decide) (by decide)
    change (left.states 40).mem "vmul_9" i.val=(left.states 40).mem "vmul_9" i.val at lf
    have rf := candidate_read M initial right (100 : Fin 290) 132 i.val (by decide) (by decide)
    change (right.states 132).mem "candidate_vmul_36" i.val=(right.states 101).mem "candidate_vmul_36" i.val at rf
    exact lf.trans ((v39 i).trans rf.symm)
  have d40_1 : ∀ i : Fin 512, (left.states 40).mem "vto_copy_4" i.val=(right.states 132).mem "candidate_vto_copy_4" i.val := by
    intro i
    have lf := original_read M initial left (36 : Fin 290) 40 i.val (by decide) (by decide)
    change (left.states 40).mem "vto_copy_4" i.val=(left.states 37).mem "vto_copy_4" i.val at lf
    have rf := candidate_read M initial right (4 : Fin 290) 132 i.val (by decide) (by decide)
    change (right.states 132).mem "candidate_vto_copy_4" i.val=(right.states 5).mem "candidate_vto_copy_4" i.val at rf
    exact lf.trans ((v36 i).trans rf.symm)
  have v40 : ∀ i : Fin 512, (left.states 41).mem "vaddcmul_4" i.val=(right.states 133).mem "candidate_vaddcmul_4" i.val := by
    intro i
    exact pair40_same_run M (left.states 40) (right.states 132) (left.states 41) (right.states 133)
      (left.step (40 : Fin 290)) (right.step (132 : Fin 290)) d40_0 d40_1 i
  have d41_0 : ∀ i : Fin 512, (left.states 41).mem "vaddcmul_4" i.val=(right.states 164).mem "candidate_vaddcmul_4" i.val := by
    intro i
    have lf := original_read M initial left (40 : Fin 290) 41 i.val (by decide) (by decide)
    change (left.states 41).mem "vaddcmul_4" i.val=(left.states 41).mem "vaddcmul_4" i.val at lf
    have rf := candidate_read M initial right (132 : Fin 290) 164 i.val (by decide) (by decide)
    change (right.states 164).mem "candidate_vaddcmul_4" i.val=(right.states 133).mem "candidate_vaddcmul_4" i.val at rf
    exact lf.trans ((v40 i).trans rf.symm)
  have v41 : ∀ i : Fin 512, (left.states 42).mem "vsqrt_4" i.val=(right.states 165).mem "candidate_vsqrt_4" i.val := by
    intro i
    exact pair41_same_run M (left.states 41) (right.states 164) (left.states 42) (right.states 165)
      (left.step (41 : Fin 290)) (right.step (164 : Fin 290)) d41_0 i
  have d42_0 : ∀ i : Fin 512, (left.states 42).mem "vsqrt_4" i.val=(right.states 196).mem "candidate_vsqrt_4" i.val := by
    intro i
    have lf := original_read M initial left (41 : Fin 290) 42 i.val (by decide) (by decide)
    change (left.states 42).mem "vsqrt_4" i.val=(left.states 42).mem "vsqrt_4" i.val at lf
    have rf := candidate_read M initial right (164 : Fin 290) 196 i.val (by decide) (by decide)
    change (right.states 196).mem "candidate_vsqrt_4" i.val=(right.states 165).mem "candidate_vsqrt_4" i.val at rf
    exact lf.trans ((v41 i).trans rf.symm)
  have v42 : ∀ i : Fin 512, (left.states 43).mem "vdiv_4" i.val=(right.states 197).mem "candidate_vdiv_4" i.val := by
    intro i
    exact pair42_same_run M (left.states 42) (right.states 196) (left.states 43) (right.states 197)
      (left.step (42 : Fin 290)) (right.step (196 : Fin 290)) d42_0 i
  have d43_0 : ∀ i : Fin 512, (left.states 43).mem "vdiv_4" i.val=(right.states 228).mem "candidate_vdiv_4" i.val := by
    intro i
    have lf := original_read M initial left (42 : Fin 290) 43 i.val (by decide) (by decide)
    change (left.states 43).mem "vdiv_4" i.val=(left.states 43).mem "vdiv_4" i.val at lf
    have rf := candidate_read M initial right (196 : Fin 290) 228 i.val (by decide) (by decide)
    change (right.states 228).mem "candidate_vdiv_4" i.val=(right.states 197).mem "candidate_vdiv_4" i.val at rf
    exact lf.trans ((v42 i).trans rf.symm)
  have v43 : ∀ i : Fin 512, (left.states 44).mem "vadd_4" i.val=(right.states 229).mem "candidate_vadd_4" i.val := by
    intro i
    exact pair43_same_run M (left.states 43) (right.states 228) (left.states 44) (right.states 229)
      (left.step (43 : Fin 290)) (right.step (228 : Fin 290)) d43_0 i
  have d44_0 : ∀ i : Fin 512, (left.states 44).mem "vmul_8" i.val=(right.states 260).mem "candidate_vmul_4" i.val := by
    intro i
    have lf := original_read M initial left (37 : Fin 290) 44 i.val (by decide) (by decide)
    change (left.states 44).mem "vmul_8" i.val=(left.states 38).mem "vmul_8" i.val at lf
    have rf := candidate_read M initial right (36 : Fin 290) 260 i.val (by decide) (by decide)
    change (right.states 260).mem "candidate_vmul_4" i.val=(right.states 37).mem "candidate_vmul_4" i.val at rf
    exact lf.trans ((v37 i).trans rf.symm)
  have d44_1 : ∀ i : Fin 512, (left.states 44).mem "vlerp_4" i.val=(right.states 260).mem "candidate_vlerp_4" i.val := by
    intro i
    have lf := original_read M initial left (38 : Fin 290) 44 i.val (by decide) (by decide)
    change (left.states 44).mem "vlerp_4" i.val=(left.states 39).mem "vlerp_4" i.val at lf
    have rf := candidate_read M initial right (68 : Fin 290) 260 i.val (by decide) (by decide)
    change (right.states 260).mem "candidate_vlerp_4" i.val=(right.states 69).mem "candidate_vlerp_4" i.val at rf
    exact lf.trans ((v38 i).trans rf.symm)
  have d44_2 : ∀ i : Fin 512, (left.states 44).mem "vadd_4" i.val=(right.states 260).mem "candidate_vadd_4" i.val := by
    intro i
    have lf := original_read M initial left (43 : Fin 290) 44 i.val (by decide) (by decide)
    change (left.states 44).mem "vadd_4" i.val=(left.states 44).mem "vadd_4" i.val at lf
    have rf := candidate_read M initial right (228 : Fin 290) 260 i.val (by decide) (by decide)
    change (right.states 260).mem "candidate_vadd_4" i.val=(right.states 229).mem "candidate_vadd_4" i.val at rf
    exact lf.trans ((v43 i).trans rf.symm)
  have v44 : ∀ i : Fin 512, (left.states 45).mem "vaddcdiv_4" i.val=(right.states 261).mem "candidate_vaddcdiv_4" i.val := by
    intro i
    exact pair44_same_run M (left.states 44) (right.states 260) (left.states 45) (right.states 261)
      (left.step (44 : Fin 290)) (right.step (260 : Fin 290)) d44_0 d44_1 d44_2 i
  have d45_0 : ∀ i : Fin 16384, (left.states 45).mem "input0" i.val=(right.states 5).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 45 i.val (by decide),
      candidate_input0_before M initial right 5 i.val (by decide)]
  have v45 : ∀ i : Fin 512, (left.states 46).mem "vto_copy_5" i.val=(right.states 6).mem "candidate_vto_copy_5" i.val := by
    intro i
    exact pair45_same_run M (left.states 45) (right.states 5) (left.states 46) (right.states 6)
      (left.step (45 : Fin 290)) (right.step (5 : Fin 290)) d45_0 i
  have d46_0 : ∀ i : Fin 16384, (left.states 46).mem "parameter0" i.val=(right.states 37).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 46 i.val (by decide),
      candidate_parameter0_before M initial right 37 i.val (by decide)]
  have v46 : ∀ i : Fin 512, (left.states 47).mem "vmul_10" i.val=(right.states 38).mem "candidate_vmul_5" i.val := by
    intro i
    exact pair46_same_run M (left.states 46) (right.states 37) (left.states 47) (right.states 38)
      (left.step (46 : Fin 290)) (right.step (37 : Fin 290)) d46_0 i
  have d47_0 : ∀ i : Fin 512, (left.states 47).mem "vto_copy_5" i.val=(right.states 69).mem "candidate_vto_copy_5" i.val := by
    intro i
    have lf := original_read M initial left (45 : Fin 290) 47 i.val (by decide) (by decide)
    change (left.states 47).mem "vto_copy_5" i.val=(left.states 46).mem "vto_copy_5" i.val at lf
    have rf := candidate_read M initial right (5 : Fin 290) 69 i.val (by decide) (by decide)
    change (right.states 69).mem "candidate_vto_copy_5" i.val=(right.states 6).mem "candidate_vto_copy_5" i.val at rf
    exact lf.trans ((v45 i).trans rf.symm)
  have v47 : ∀ i : Fin 512, (left.states 48).mem "vlerp_5" i.val=(right.states 70).mem "candidate_vlerp_5" i.val := by
    intro i
    exact pair47_same_run M (left.states 47) (right.states 69) (left.states 48) (right.states 70)
      (left.step (47 : Fin 290)) (right.step (69 : Fin 290)) d47_0 i
  have v48 : ∀ i : Fin 512, (left.states 49).mem "vmul_11" i.val=(right.states 102).mem "candidate_vmul_37" i.val := by
    intro i
    exact pair48_same_run M (left.states 48) (right.states 101) (left.states 49) (right.states 102)
      (left.step (48 : Fin 290)) (right.step (101 : Fin 290))  i
  have d49_0 : ∀ i : Fin 512, (left.states 49).mem "vmul_11" i.val=(right.states 133).mem "candidate_vmul_37" i.val := by
    intro i
    have lf := original_read M initial left (48 : Fin 290) 49 i.val (by decide) (by decide)
    change (left.states 49).mem "vmul_11" i.val=(left.states 49).mem "vmul_11" i.val at lf
    have rf := candidate_read M initial right (101 : Fin 290) 133 i.val (by decide) (by decide)
    change (right.states 133).mem "candidate_vmul_37" i.val=(right.states 102).mem "candidate_vmul_37" i.val at rf
    exact lf.trans ((v48 i).trans rf.symm)
  have d49_1 : ∀ i : Fin 512, (left.states 49).mem "vto_copy_5" i.val=(right.states 133).mem "candidate_vto_copy_5" i.val := by
    intro i
    have lf := original_read M initial left (45 : Fin 290) 49 i.val (by decide) (by decide)
    change (left.states 49).mem "vto_copy_5" i.val=(left.states 46).mem "vto_copy_5" i.val at lf
    have rf := candidate_read M initial right (5 : Fin 290) 133 i.val (by decide) (by decide)
    change (right.states 133).mem "candidate_vto_copy_5" i.val=(right.states 6).mem "candidate_vto_copy_5" i.val at rf
    exact lf.trans ((v45 i).trans rf.symm)
  have v49 : ∀ i : Fin 512, (left.states 50).mem "vaddcmul_5" i.val=(right.states 134).mem "candidate_vaddcmul_5" i.val := by
    intro i
    exact pair49_same_run M (left.states 49) (right.states 133) (left.states 50) (right.states 134)
      (left.step (49 : Fin 290)) (right.step (133 : Fin 290)) d49_0 d49_1 i
  have d50_0 : ∀ i : Fin 512, (left.states 50).mem "vaddcmul_5" i.val=(right.states 165).mem "candidate_vaddcmul_5" i.val := by
    intro i
    have lf := original_read M initial left (49 : Fin 290) 50 i.val (by decide) (by decide)
    change (left.states 50).mem "vaddcmul_5" i.val=(left.states 50).mem "vaddcmul_5" i.val at lf
    have rf := candidate_read M initial right (133 : Fin 290) 165 i.val (by decide) (by decide)
    change (right.states 165).mem "candidate_vaddcmul_5" i.val=(right.states 134).mem "candidate_vaddcmul_5" i.val at rf
    exact lf.trans ((v49 i).trans rf.symm)
  have v50 : ∀ i : Fin 512, (left.states 51).mem "vsqrt_5" i.val=(right.states 166).mem "candidate_vsqrt_5" i.val := by
    intro i
    exact pair50_same_run M (left.states 50) (right.states 165) (left.states 51) (right.states 166)
      (left.step (50 : Fin 290)) (right.step (165 : Fin 290)) d50_0 i
  have d51_0 : ∀ i : Fin 512, (left.states 51).mem "vsqrt_5" i.val=(right.states 197).mem "candidate_vsqrt_5" i.val := by
    intro i
    have lf := original_read M initial left (50 : Fin 290) 51 i.val (by decide) (by decide)
    change (left.states 51).mem "vsqrt_5" i.val=(left.states 51).mem "vsqrt_5" i.val at lf
    have rf := candidate_read M initial right (165 : Fin 290) 197 i.val (by decide) (by decide)
    change (right.states 197).mem "candidate_vsqrt_5" i.val=(right.states 166).mem "candidate_vsqrt_5" i.val at rf
    exact lf.trans ((v50 i).trans rf.symm)
  have v51 : ∀ i : Fin 512, (left.states 52).mem "vdiv_5" i.val=(right.states 198).mem "candidate_vdiv_5" i.val := by
    intro i
    exact pair51_same_run M (left.states 51) (right.states 197) (left.states 52) (right.states 198)
      (left.step (51 : Fin 290)) (right.step (197 : Fin 290)) d51_0 i
  have d52_0 : ∀ i : Fin 512, (left.states 52).mem "vdiv_5" i.val=(right.states 229).mem "candidate_vdiv_5" i.val := by
    intro i
    have lf := original_read M initial left (51 : Fin 290) 52 i.val (by decide) (by decide)
    change (left.states 52).mem "vdiv_5" i.val=(left.states 52).mem "vdiv_5" i.val at lf
    have rf := candidate_read M initial right (197 : Fin 290) 229 i.val (by decide) (by decide)
    change (right.states 229).mem "candidate_vdiv_5" i.val=(right.states 198).mem "candidate_vdiv_5" i.val at rf
    exact lf.trans ((v51 i).trans rf.symm)
  have v52 : ∀ i : Fin 512, (left.states 53).mem "vadd_5" i.val=(right.states 230).mem "candidate_vadd_5" i.val := by
    intro i
    exact pair52_same_run M (left.states 52) (right.states 229) (left.states 53) (right.states 230)
      (left.step (52 : Fin 290)) (right.step (229 : Fin 290)) d52_0 i
  have d53_0 : ∀ i : Fin 512, (left.states 53).mem "vmul_10" i.val=(right.states 261).mem "candidate_vmul_5" i.val := by
    intro i
    have lf := original_read M initial left (46 : Fin 290) 53 i.val (by decide) (by decide)
    change (left.states 53).mem "vmul_10" i.val=(left.states 47).mem "vmul_10" i.val at lf
    have rf := candidate_read M initial right (37 : Fin 290) 261 i.val (by decide) (by decide)
    change (right.states 261).mem "candidate_vmul_5" i.val=(right.states 38).mem "candidate_vmul_5" i.val at rf
    exact lf.trans ((v46 i).trans rf.symm)
  have d53_1 : ∀ i : Fin 512, (left.states 53).mem "vlerp_5" i.val=(right.states 261).mem "candidate_vlerp_5" i.val := by
    intro i
    have lf := original_read M initial left (47 : Fin 290) 53 i.val (by decide) (by decide)
    change (left.states 53).mem "vlerp_5" i.val=(left.states 48).mem "vlerp_5" i.val at lf
    have rf := candidate_read M initial right (69 : Fin 290) 261 i.val (by decide) (by decide)
    change (right.states 261).mem "candidate_vlerp_5" i.val=(right.states 70).mem "candidate_vlerp_5" i.val at rf
    exact lf.trans ((v47 i).trans rf.symm)
  have d53_2 : ∀ i : Fin 512, (left.states 53).mem "vadd_5" i.val=(right.states 261).mem "candidate_vadd_5" i.val := by
    intro i
    have lf := original_read M initial left (52 : Fin 290) 53 i.val (by decide) (by decide)
    change (left.states 53).mem "vadd_5" i.val=(left.states 53).mem "vadd_5" i.val at lf
    have rf := candidate_read M initial right (229 : Fin 290) 261 i.val (by decide) (by decide)
    change (right.states 261).mem "candidate_vadd_5" i.val=(right.states 230).mem "candidate_vadd_5" i.val at rf
    exact lf.trans ((v52 i).trans rf.symm)
  have v53 : ∀ i : Fin 512, (left.states 54).mem "vaddcdiv_5" i.val=(right.states 262).mem "candidate_vaddcdiv_5" i.val := by
    intro i
    exact pair53_same_run M (left.states 53) (right.states 261) (left.states 54) (right.states 262)
      (left.step (53 : Fin 290)) (right.step (261 : Fin 290)) d53_0 d53_1 d53_2 i
  have d54_0 : ∀ i : Fin 16384, (left.states 54).mem "input0" i.val=(right.states 6).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 54 i.val (by decide),
      candidate_input0_before M initial right 6 i.val (by decide)]
  have v54 : ∀ i : Fin 512, (left.states 55).mem "vto_copy_6" i.val=(right.states 7).mem "candidate_vto_copy_6" i.val := by
    intro i
    exact pair54_same_run M (left.states 54) (right.states 6) (left.states 55) (right.states 7)
      (left.step (54 : Fin 290)) (right.step (6 : Fin 290)) d54_0 i
  have d55_0 : ∀ i : Fin 16384, (left.states 55).mem "parameter0" i.val=(right.states 38).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 55 i.val (by decide),
      candidate_parameter0_before M initial right 38 i.val (by decide)]
  have v55 : ∀ i : Fin 512, (left.states 56).mem "vmul_12" i.val=(right.states 39).mem "candidate_vmul_6" i.val := by
    intro i
    exact pair55_same_run M (left.states 55) (right.states 38) (left.states 56) (right.states 39)
      (left.step (55 : Fin 290)) (right.step (38 : Fin 290)) d55_0 i
  have d56_0 : ∀ i : Fin 512, (left.states 56).mem "vto_copy_6" i.val=(right.states 70).mem "candidate_vto_copy_6" i.val := by
    intro i
    have lf := original_read M initial left (54 : Fin 290) 56 i.val (by decide) (by decide)
    change (left.states 56).mem "vto_copy_6" i.val=(left.states 55).mem "vto_copy_6" i.val at lf
    have rf := candidate_read M initial right (6 : Fin 290) 70 i.val (by decide) (by decide)
    change (right.states 70).mem "candidate_vto_copy_6" i.val=(right.states 7).mem "candidate_vto_copy_6" i.val at rf
    exact lf.trans ((v54 i).trans rf.symm)
  have v56 : ∀ i : Fin 512, (left.states 57).mem "vlerp_6" i.val=(right.states 71).mem "candidate_vlerp_6" i.val := by
    intro i
    exact pair56_same_run M (left.states 56) (right.states 70) (left.states 57) (right.states 71)
      (left.step (56 : Fin 290)) (right.step (70 : Fin 290)) d56_0 i
  have v57 : ∀ i : Fin 512, (left.states 58).mem "vmul_13" i.val=(right.states 103).mem "candidate_vmul_38" i.val := by
    intro i
    exact pair57_same_run M (left.states 57) (right.states 102) (left.states 58) (right.states 103)
      (left.step (57 : Fin 290)) (right.step (102 : Fin 290))  i
  have d58_0 : ∀ i : Fin 512, (left.states 58).mem "vmul_13" i.val=(right.states 134).mem "candidate_vmul_38" i.val := by
    intro i
    have lf := original_read M initial left (57 : Fin 290) 58 i.val (by decide) (by decide)
    change (left.states 58).mem "vmul_13" i.val=(left.states 58).mem "vmul_13" i.val at lf
    have rf := candidate_read M initial right (102 : Fin 290) 134 i.val (by decide) (by decide)
    change (right.states 134).mem "candidate_vmul_38" i.val=(right.states 103).mem "candidate_vmul_38" i.val at rf
    exact lf.trans ((v57 i).trans rf.symm)
  have d58_1 : ∀ i : Fin 512, (left.states 58).mem "vto_copy_6" i.val=(right.states 134).mem "candidate_vto_copy_6" i.val := by
    intro i
    have lf := original_read M initial left (54 : Fin 290) 58 i.val (by decide) (by decide)
    change (left.states 58).mem "vto_copy_6" i.val=(left.states 55).mem "vto_copy_6" i.val at lf
    have rf := candidate_read M initial right (6 : Fin 290) 134 i.val (by decide) (by decide)
    change (right.states 134).mem "candidate_vto_copy_6" i.val=(right.states 7).mem "candidate_vto_copy_6" i.val at rf
    exact lf.trans ((v54 i).trans rf.symm)
  have v58 : ∀ i : Fin 512, (left.states 59).mem "vaddcmul_6" i.val=(right.states 135).mem "candidate_vaddcmul_6" i.val := by
    intro i
    exact pair58_same_run M (left.states 58) (right.states 134) (left.states 59) (right.states 135)
      (left.step (58 : Fin 290)) (right.step (134 : Fin 290)) d58_0 d58_1 i
  have d59_0 : ∀ i : Fin 512, (left.states 59).mem "vaddcmul_6" i.val=(right.states 166).mem "candidate_vaddcmul_6" i.val := by
    intro i
    have lf := original_read M initial left (58 : Fin 290) 59 i.val (by decide) (by decide)
    change (left.states 59).mem "vaddcmul_6" i.val=(left.states 59).mem "vaddcmul_6" i.val at lf
    have rf := candidate_read M initial right (134 : Fin 290) 166 i.val (by decide) (by decide)
    change (right.states 166).mem "candidate_vaddcmul_6" i.val=(right.states 135).mem "candidate_vaddcmul_6" i.val at rf
    exact lf.trans ((v58 i).trans rf.symm)
  have v59 : ∀ i : Fin 512, (left.states 60).mem "vsqrt_6" i.val=(right.states 167).mem "candidate_vsqrt_6" i.val := by
    intro i
    exact pair59_same_run M (left.states 59) (right.states 166) (left.states 60) (right.states 167)
      (left.step (59 : Fin 290)) (right.step (166 : Fin 290)) d59_0 i
  have d60_0 : ∀ i : Fin 512, (left.states 60).mem "vsqrt_6" i.val=(right.states 198).mem "candidate_vsqrt_6" i.val := by
    intro i
    have lf := original_read M initial left (59 : Fin 290) 60 i.val (by decide) (by decide)
    change (left.states 60).mem "vsqrt_6" i.val=(left.states 60).mem "vsqrt_6" i.val at lf
    have rf := candidate_read M initial right (166 : Fin 290) 198 i.val (by decide) (by decide)
    change (right.states 198).mem "candidate_vsqrt_6" i.val=(right.states 167).mem "candidate_vsqrt_6" i.val at rf
    exact lf.trans ((v59 i).trans rf.symm)
  have v60 : ∀ i : Fin 512, (left.states 61).mem "vdiv_6" i.val=(right.states 199).mem "candidate_vdiv_6" i.val := by
    intro i
    exact pair60_same_run M (left.states 60) (right.states 198) (left.states 61) (right.states 199)
      (left.step (60 : Fin 290)) (right.step (198 : Fin 290)) d60_0 i
  have d61_0 : ∀ i : Fin 512, (left.states 61).mem "vdiv_6" i.val=(right.states 230).mem "candidate_vdiv_6" i.val := by
    intro i
    have lf := original_read M initial left (60 : Fin 290) 61 i.val (by decide) (by decide)
    change (left.states 61).mem "vdiv_6" i.val=(left.states 61).mem "vdiv_6" i.val at lf
    have rf := candidate_read M initial right (198 : Fin 290) 230 i.val (by decide) (by decide)
    change (right.states 230).mem "candidate_vdiv_6" i.val=(right.states 199).mem "candidate_vdiv_6" i.val at rf
    exact lf.trans ((v60 i).trans rf.symm)
  have v61 : ∀ i : Fin 512, (left.states 62).mem "vadd_6" i.val=(right.states 231).mem "candidate_vadd_6" i.val := by
    intro i
    exact pair61_same_run M (left.states 61) (right.states 230) (left.states 62) (right.states 231)
      (left.step (61 : Fin 290)) (right.step (230 : Fin 290)) d61_0 i
  have d62_0 : ∀ i : Fin 512, (left.states 62).mem "vmul_12" i.val=(right.states 262).mem "candidate_vmul_6" i.val := by
    intro i
    have lf := original_read M initial left (55 : Fin 290) 62 i.val (by decide) (by decide)
    change (left.states 62).mem "vmul_12" i.val=(left.states 56).mem "vmul_12" i.val at lf
    have rf := candidate_read M initial right (38 : Fin 290) 262 i.val (by decide) (by decide)
    change (right.states 262).mem "candidate_vmul_6" i.val=(right.states 39).mem "candidate_vmul_6" i.val at rf
    exact lf.trans ((v55 i).trans rf.symm)
  have d62_1 : ∀ i : Fin 512, (left.states 62).mem "vlerp_6" i.val=(right.states 262).mem "candidate_vlerp_6" i.val := by
    intro i
    have lf := original_read M initial left (56 : Fin 290) 62 i.val (by decide) (by decide)
    change (left.states 62).mem "vlerp_6" i.val=(left.states 57).mem "vlerp_6" i.val at lf
    have rf := candidate_read M initial right (70 : Fin 290) 262 i.val (by decide) (by decide)
    change (right.states 262).mem "candidate_vlerp_6" i.val=(right.states 71).mem "candidate_vlerp_6" i.val at rf
    exact lf.trans ((v56 i).trans rf.symm)
  have d62_2 : ∀ i : Fin 512, (left.states 62).mem "vadd_6" i.val=(right.states 262).mem "candidate_vadd_6" i.val := by
    intro i
    have lf := original_read M initial left (61 : Fin 290) 62 i.val (by decide) (by decide)
    change (left.states 62).mem "vadd_6" i.val=(left.states 62).mem "vadd_6" i.val at lf
    have rf := candidate_read M initial right (230 : Fin 290) 262 i.val (by decide) (by decide)
    change (right.states 262).mem "candidate_vadd_6" i.val=(right.states 231).mem "candidate_vadd_6" i.val at rf
    exact lf.trans ((v61 i).trans rf.symm)
  have v62 : ∀ i : Fin 512, (left.states 63).mem "vaddcdiv_6" i.val=(right.states 263).mem "candidate_vaddcdiv_6" i.val := by
    intro i
    exact pair62_same_run M (left.states 62) (right.states 262) (left.states 63) (right.states 263)
      (left.step (62 : Fin 290)) (right.step (262 : Fin 290)) d62_0 d62_1 d62_2 i
  have d63_0 : ∀ i : Fin 16384, (left.states 63).mem "input0" i.val=(right.states 7).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 63 i.val (by decide),
      candidate_input0_before M initial right 7 i.val (by decide)]
  have v63 : ∀ i : Fin 512, (left.states 64).mem "vto_copy_7" i.val=(right.states 8).mem "candidate_vto_copy_7" i.val := by
    intro i
    exact pair63_same_run M (left.states 63) (right.states 7) (left.states 64) (right.states 8)
      (left.step (63 : Fin 290)) (right.step (7 : Fin 290)) d63_0 i
  have d64_0 : ∀ i : Fin 16384, (left.states 64).mem "parameter0" i.val=(right.states 39).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 64 i.val (by decide),
      candidate_parameter0_before M initial right 39 i.val (by decide)]
  have v64 : ∀ i : Fin 512, (left.states 65).mem "vmul_14" i.val=(right.states 40).mem "candidate_vmul_7" i.val := by
    intro i
    exact pair64_same_run M (left.states 64) (right.states 39) (left.states 65) (right.states 40)
      (left.step (64 : Fin 290)) (right.step (39 : Fin 290)) d64_0 i
  have d65_0 : ∀ i : Fin 512, (left.states 65).mem "vto_copy_7" i.val=(right.states 71).mem "candidate_vto_copy_7" i.val := by
    intro i
    have lf := original_read M initial left (63 : Fin 290) 65 i.val (by decide) (by decide)
    change (left.states 65).mem "vto_copy_7" i.val=(left.states 64).mem "vto_copy_7" i.val at lf
    have rf := candidate_read M initial right (7 : Fin 290) 71 i.val (by decide) (by decide)
    change (right.states 71).mem "candidate_vto_copy_7" i.val=(right.states 8).mem "candidate_vto_copy_7" i.val at rf
    exact lf.trans ((v63 i).trans rf.symm)
  have v65 : ∀ i : Fin 512, (left.states 66).mem "vlerp_7" i.val=(right.states 72).mem "candidate_vlerp_7" i.val := by
    intro i
    exact pair65_same_run M (left.states 65) (right.states 71) (left.states 66) (right.states 72)
      (left.step (65 : Fin 290)) (right.step (71 : Fin 290)) d65_0 i
  have v66 : ∀ i : Fin 512, (left.states 67).mem "vmul_15" i.val=(right.states 104).mem "candidate_vmul_39" i.val := by
    intro i
    exact pair66_same_run M (left.states 66) (right.states 103) (left.states 67) (right.states 104)
      (left.step (66 : Fin 290)) (right.step (103 : Fin 290))  i
  have d67_0 : ∀ i : Fin 512, (left.states 67).mem "vmul_15" i.val=(right.states 135).mem "candidate_vmul_39" i.val := by
    intro i
    have lf := original_read M initial left (66 : Fin 290) 67 i.val (by decide) (by decide)
    change (left.states 67).mem "vmul_15" i.val=(left.states 67).mem "vmul_15" i.val at lf
    have rf := candidate_read M initial right (103 : Fin 290) 135 i.val (by decide) (by decide)
    change (right.states 135).mem "candidate_vmul_39" i.val=(right.states 104).mem "candidate_vmul_39" i.val at rf
    exact lf.trans ((v66 i).trans rf.symm)
  have d67_1 : ∀ i : Fin 512, (left.states 67).mem "vto_copy_7" i.val=(right.states 135).mem "candidate_vto_copy_7" i.val := by
    intro i
    have lf := original_read M initial left (63 : Fin 290) 67 i.val (by decide) (by decide)
    change (left.states 67).mem "vto_copy_7" i.val=(left.states 64).mem "vto_copy_7" i.val at lf
    have rf := candidate_read M initial right (7 : Fin 290) 135 i.val (by decide) (by decide)
    change (right.states 135).mem "candidate_vto_copy_7" i.val=(right.states 8).mem "candidate_vto_copy_7" i.val at rf
    exact lf.trans ((v63 i).trans rf.symm)
  have v67 : ∀ i : Fin 512, (left.states 68).mem "vaddcmul_7" i.val=(right.states 136).mem "candidate_vaddcmul_7" i.val := by
    intro i
    exact pair67_same_run M (left.states 67) (right.states 135) (left.states 68) (right.states 136)
      (left.step (67 : Fin 290)) (right.step (135 : Fin 290)) d67_0 d67_1 i
  have d68_0 : ∀ i : Fin 512, (left.states 68).mem "vaddcmul_7" i.val=(right.states 167).mem "candidate_vaddcmul_7" i.val := by
    intro i
    have lf := original_read M initial left (67 : Fin 290) 68 i.val (by decide) (by decide)
    change (left.states 68).mem "vaddcmul_7" i.val=(left.states 68).mem "vaddcmul_7" i.val at lf
    have rf := candidate_read M initial right (135 : Fin 290) 167 i.val (by decide) (by decide)
    change (right.states 167).mem "candidate_vaddcmul_7" i.val=(right.states 136).mem "candidate_vaddcmul_7" i.val at rf
    exact lf.trans ((v67 i).trans rf.symm)
  have v68 : ∀ i : Fin 512, (left.states 69).mem "vsqrt_7" i.val=(right.states 168).mem "candidate_vsqrt_7" i.val := by
    intro i
    exact pair68_same_run M (left.states 68) (right.states 167) (left.states 69) (right.states 168)
      (left.step (68 : Fin 290)) (right.step (167 : Fin 290)) d68_0 i
  have d69_0 : ∀ i : Fin 512, (left.states 69).mem "vsqrt_7" i.val=(right.states 199).mem "candidate_vsqrt_7" i.val := by
    intro i
    have lf := original_read M initial left (68 : Fin 290) 69 i.val (by decide) (by decide)
    change (left.states 69).mem "vsqrt_7" i.val=(left.states 69).mem "vsqrt_7" i.val at lf
    have rf := candidate_read M initial right (167 : Fin 290) 199 i.val (by decide) (by decide)
    change (right.states 199).mem "candidate_vsqrt_7" i.val=(right.states 168).mem "candidate_vsqrt_7" i.val at rf
    exact lf.trans ((v68 i).trans rf.symm)
  have v69 : ∀ i : Fin 512, (left.states 70).mem "vdiv_7" i.val=(right.states 200).mem "candidate_vdiv_7" i.val := by
    intro i
    exact pair69_same_run M (left.states 69) (right.states 199) (left.states 70) (right.states 200)
      (left.step (69 : Fin 290)) (right.step (199 : Fin 290)) d69_0 i
  have d70_0 : ∀ i : Fin 512, (left.states 70).mem "vdiv_7" i.val=(right.states 231).mem "candidate_vdiv_7" i.val := by
    intro i
    have lf := original_read M initial left (69 : Fin 290) 70 i.val (by decide) (by decide)
    change (left.states 70).mem "vdiv_7" i.val=(left.states 70).mem "vdiv_7" i.val at lf
    have rf := candidate_read M initial right (199 : Fin 290) 231 i.val (by decide) (by decide)
    change (right.states 231).mem "candidate_vdiv_7" i.val=(right.states 200).mem "candidate_vdiv_7" i.val at rf
    exact lf.trans ((v69 i).trans rf.symm)
  have v70 : ∀ i : Fin 512, (left.states 71).mem "vadd_7" i.val=(right.states 232).mem "candidate_vadd_7" i.val := by
    intro i
    exact pair70_same_run M (left.states 70) (right.states 231) (left.states 71) (right.states 232)
      (left.step (70 : Fin 290)) (right.step (231 : Fin 290)) d70_0 i
  have d71_0 : ∀ i : Fin 512, (left.states 71).mem "vmul_14" i.val=(right.states 263).mem "candidate_vmul_7" i.val := by
    intro i
    have lf := original_read M initial left (64 : Fin 290) 71 i.val (by decide) (by decide)
    change (left.states 71).mem "vmul_14" i.val=(left.states 65).mem "vmul_14" i.val at lf
    have rf := candidate_read M initial right (39 : Fin 290) 263 i.val (by decide) (by decide)
    change (right.states 263).mem "candidate_vmul_7" i.val=(right.states 40).mem "candidate_vmul_7" i.val at rf
    exact lf.trans ((v64 i).trans rf.symm)
  have d71_1 : ∀ i : Fin 512, (left.states 71).mem "vlerp_7" i.val=(right.states 263).mem "candidate_vlerp_7" i.val := by
    intro i
    have lf := original_read M initial left (65 : Fin 290) 71 i.val (by decide) (by decide)
    change (left.states 71).mem "vlerp_7" i.val=(left.states 66).mem "vlerp_7" i.val at lf
    have rf := candidate_read M initial right (71 : Fin 290) 263 i.val (by decide) (by decide)
    change (right.states 263).mem "candidate_vlerp_7" i.val=(right.states 72).mem "candidate_vlerp_7" i.val at rf
    exact lf.trans ((v65 i).trans rf.symm)
  have d71_2 : ∀ i : Fin 512, (left.states 71).mem "vadd_7" i.val=(right.states 263).mem "candidate_vadd_7" i.val := by
    intro i
    have lf := original_read M initial left (70 : Fin 290) 71 i.val (by decide) (by decide)
    change (left.states 71).mem "vadd_7" i.val=(left.states 71).mem "vadd_7" i.val at lf
    have rf := candidate_read M initial right (231 : Fin 290) 263 i.val (by decide) (by decide)
    change (right.states 263).mem "candidate_vadd_7" i.val=(right.states 232).mem "candidate_vadd_7" i.val at rf
    exact lf.trans ((v70 i).trans rf.symm)
  have v71 : ∀ i : Fin 512, (left.states 72).mem "vaddcdiv_7" i.val=(right.states 264).mem "candidate_vaddcdiv_7" i.val := by
    intro i
    exact pair71_same_run M (left.states 71) (right.states 263) (left.states 72) (right.states 264)
      (left.step (71 : Fin 290)) (right.step (263 : Fin 290)) d71_0 d71_1 d71_2 i
  have d72_0 : ∀ i : Fin 16384, (left.states 72).mem "input0" i.val=(right.states 8).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 72 i.val (by decide),
      candidate_input0_before M initial right 8 i.val (by decide)]
  have v72 : ∀ i : Fin 512, (left.states 73).mem "vto_copy_8" i.val=(right.states 9).mem "candidate_vto_copy_8" i.val := by
    intro i
    exact pair72_same_run M (left.states 72) (right.states 8) (left.states 73) (right.states 9)
      (left.step (72 : Fin 290)) (right.step (8 : Fin 290)) d72_0 i
  have d73_0 : ∀ i : Fin 16384, (left.states 73).mem "parameter0" i.val=(right.states 40).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 73 i.val (by decide),
      candidate_parameter0_before M initial right 40 i.val (by decide)]
  have v73 : ∀ i : Fin 512, (left.states 74).mem "vmul_16" i.val=(right.states 41).mem "candidate_vmul_8" i.val := by
    intro i
    exact pair73_same_run M (left.states 73) (right.states 40) (left.states 74) (right.states 41)
      (left.step (73 : Fin 290)) (right.step (40 : Fin 290)) d73_0 i
  have d74_0 : ∀ i : Fin 512, (left.states 74).mem "vto_copy_8" i.val=(right.states 72).mem "candidate_vto_copy_8" i.val := by
    intro i
    have lf := original_read M initial left (72 : Fin 290) 74 i.val (by decide) (by decide)
    change (left.states 74).mem "vto_copy_8" i.val=(left.states 73).mem "vto_copy_8" i.val at lf
    have rf := candidate_read M initial right (8 : Fin 290) 72 i.val (by decide) (by decide)
    change (right.states 72).mem "candidate_vto_copy_8" i.val=(right.states 9).mem "candidate_vto_copy_8" i.val at rf
    exact lf.trans ((v72 i).trans rf.symm)
  have v74 : ∀ i : Fin 512, (left.states 75).mem "vlerp_8" i.val=(right.states 73).mem "candidate_vlerp_8" i.val := by
    intro i
    exact pair74_same_run M (left.states 74) (right.states 72) (left.states 75) (right.states 73)
      (left.step (74 : Fin 290)) (right.step (72 : Fin 290)) d74_0 i
  have v75 : ∀ i : Fin 512, (left.states 76).mem "vmul_17" i.val=(right.states 105).mem "candidate_vmul_40" i.val := by
    intro i
    exact pair75_same_run M (left.states 75) (right.states 104) (left.states 76) (right.states 105)
      (left.step (75 : Fin 290)) (right.step (104 : Fin 290))  i
  have d76_0 : ∀ i : Fin 512, (left.states 76).mem "vmul_17" i.val=(right.states 136).mem "candidate_vmul_40" i.val := by
    intro i
    have lf := original_read M initial left (75 : Fin 290) 76 i.val (by decide) (by decide)
    change (left.states 76).mem "vmul_17" i.val=(left.states 76).mem "vmul_17" i.val at lf
    have rf := candidate_read M initial right (104 : Fin 290) 136 i.val (by decide) (by decide)
    change (right.states 136).mem "candidate_vmul_40" i.val=(right.states 105).mem "candidate_vmul_40" i.val at rf
    exact lf.trans ((v75 i).trans rf.symm)
  have d76_1 : ∀ i : Fin 512, (left.states 76).mem "vto_copy_8" i.val=(right.states 136).mem "candidate_vto_copy_8" i.val := by
    intro i
    have lf := original_read M initial left (72 : Fin 290) 76 i.val (by decide) (by decide)
    change (left.states 76).mem "vto_copy_8" i.val=(left.states 73).mem "vto_copy_8" i.val at lf
    have rf := candidate_read M initial right (8 : Fin 290) 136 i.val (by decide) (by decide)
    change (right.states 136).mem "candidate_vto_copy_8" i.val=(right.states 9).mem "candidate_vto_copy_8" i.val at rf
    exact lf.trans ((v72 i).trans rf.symm)
  have v76 : ∀ i : Fin 512, (left.states 77).mem "vaddcmul_8" i.val=(right.states 137).mem "candidate_vaddcmul_8" i.val := by
    intro i
    exact pair76_same_run M (left.states 76) (right.states 136) (left.states 77) (right.states 137)
      (left.step (76 : Fin 290)) (right.step (136 : Fin 290)) d76_0 d76_1 i
  have d77_0 : ∀ i : Fin 512, (left.states 77).mem "vaddcmul_8" i.val=(right.states 168).mem "candidate_vaddcmul_8" i.val := by
    intro i
    have lf := original_read M initial left (76 : Fin 290) 77 i.val (by decide) (by decide)
    change (left.states 77).mem "vaddcmul_8" i.val=(left.states 77).mem "vaddcmul_8" i.val at lf
    have rf := candidate_read M initial right (136 : Fin 290) 168 i.val (by decide) (by decide)
    change (right.states 168).mem "candidate_vaddcmul_8" i.val=(right.states 137).mem "candidate_vaddcmul_8" i.val at rf
    exact lf.trans ((v76 i).trans rf.symm)
  have v77 : ∀ i : Fin 512, (left.states 78).mem "vsqrt_8" i.val=(right.states 169).mem "candidate_vsqrt_8" i.val := by
    intro i
    exact pair77_same_run M (left.states 77) (right.states 168) (left.states 78) (right.states 169)
      (left.step (77 : Fin 290)) (right.step (168 : Fin 290)) d77_0 i
  have d78_0 : ∀ i : Fin 512, (left.states 78).mem "vsqrt_8" i.val=(right.states 200).mem "candidate_vsqrt_8" i.val := by
    intro i
    have lf := original_read M initial left (77 : Fin 290) 78 i.val (by decide) (by decide)
    change (left.states 78).mem "vsqrt_8" i.val=(left.states 78).mem "vsqrt_8" i.val at lf
    have rf := candidate_read M initial right (168 : Fin 290) 200 i.val (by decide) (by decide)
    change (right.states 200).mem "candidate_vsqrt_8" i.val=(right.states 169).mem "candidate_vsqrt_8" i.val at rf
    exact lf.trans ((v77 i).trans rf.symm)
  have v78 : ∀ i : Fin 512, (left.states 79).mem "vdiv_8" i.val=(right.states 201).mem "candidate_vdiv_8" i.val := by
    intro i
    exact pair78_same_run M (left.states 78) (right.states 200) (left.states 79) (right.states 201)
      (left.step (78 : Fin 290)) (right.step (200 : Fin 290)) d78_0 i
  have d79_0 : ∀ i : Fin 512, (left.states 79).mem "vdiv_8" i.val=(right.states 232).mem "candidate_vdiv_8" i.val := by
    intro i
    have lf := original_read M initial left (78 : Fin 290) 79 i.val (by decide) (by decide)
    change (left.states 79).mem "vdiv_8" i.val=(left.states 79).mem "vdiv_8" i.val at lf
    have rf := candidate_read M initial right (200 : Fin 290) 232 i.val (by decide) (by decide)
    change (right.states 232).mem "candidate_vdiv_8" i.val=(right.states 201).mem "candidate_vdiv_8" i.val at rf
    exact lf.trans ((v78 i).trans rf.symm)
  have v79 : ∀ i : Fin 512, (left.states 80).mem "vadd_8" i.val=(right.states 233).mem "candidate_vadd_8" i.val := by
    intro i
    exact pair79_same_run M (left.states 79) (right.states 232) (left.states 80) (right.states 233)
      (left.step (79 : Fin 290)) (right.step (232 : Fin 290)) d79_0 i
  have d80_0 : ∀ i : Fin 512, (left.states 80).mem "vmul_16" i.val=(right.states 264).mem "candidate_vmul_8" i.val := by
    intro i
    have lf := original_read M initial left (73 : Fin 290) 80 i.val (by decide) (by decide)
    change (left.states 80).mem "vmul_16" i.val=(left.states 74).mem "vmul_16" i.val at lf
    have rf := candidate_read M initial right (40 : Fin 290) 264 i.val (by decide) (by decide)
    change (right.states 264).mem "candidate_vmul_8" i.val=(right.states 41).mem "candidate_vmul_8" i.val at rf
    exact lf.trans ((v73 i).trans rf.symm)
  have d80_1 : ∀ i : Fin 512, (left.states 80).mem "vlerp_8" i.val=(right.states 264).mem "candidate_vlerp_8" i.val := by
    intro i
    have lf := original_read M initial left (74 : Fin 290) 80 i.val (by decide) (by decide)
    change (left.states 80).mem "vlerp_8" i.val=(left.states 75).mem "vlerp_8" i.val at lf
    have rf := candidate_read M initial right (72 : Fin 290) 264 i.val (by decide) (by decide)
    change (right.states 264).mem "candidate_vlerp_8" i.val=(right.states 73).mem "candidate_vlerp_8" i.val at rf
    exact lf.trans ((v74 i).trans rf.symm)
  have d80_2 : ∀ i : Fin 512, (left.states 80).mem "vadd_8" i.val=(right.states 264).mem "candidate_vadd_8" i.val := by
    intro i
    have lf := original_read M initial left (79 : Fin 290) 80 i.val (by decide) (by decide)
    change (left.states 80).mem "vadd_8" i.val=(left.states 80).mem "vadd_8" i.val at lf
    have rf := candidate_read M initial right (232 : Fin 290) 264 i.val (by decide) (by decide)
    change (right.states 264).mem "candidate_vadd_8" i.val=(right.states 233).mem "candidate_vadd_8" i.val at rf
    exact lf.trans ((v79 i).trans rf.symm)
  have v80 : ∀ i : Fin 512, (left.states 81).mem "vaddcdiv_8" i.val=(right.states 265).mem "candidate_vaddcdiv_8" i.val := by
    intro i
    exact pair80_same_run M (left.states 80) (right.states 264) (left.states 81) (right.states 265)
      (left.step (80 : Fin 290)) (right.step (264 : Fin 290)) d80_0 d80_1 d80_2 i
  have d81_0 : ∀ i : Fin 16384, (left.states 81).mem "input0" i.val=(right.states 9).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 81 i.val (by decide),
      candidate_input0_before M initial right 9 i.val (by decide)]
  have v81 : ∀ i : Fin 512, (left.states 82).mem "vto_copy_9" i.val=(right.states 10).mem "candidate_vto_copy_9" i.val := by
    intro i
    exact pair81_same_run M (left.states 81) (right.states 9) (left.states 82) (right.states 10)
      (left.step (81 : Fin 290)) (right.step (9 : Fin 290)) d81_0 i
  have d82_0 : ∀ i : Fin 16384, (left.states 82).mem "parameter0" i.val=(right.states 41).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 82 i.val (by decide),
      candidate_parameter0_before M initial right 41 i.val (by decide)]
  have v82 : ∀ i : Fin 512, (left.states 83).mem "vmul_18" i.val=(right.states 42).mem "candidate_vmul_9" i.val := by
    intro i
    exact pair82_same_run M (left.states 82) (right.states 41) (left.states 83) (right.states 42)
      (left.step (82 : Fin 290)) (right.step (41 : Fin 290)) d82_0 i
  have d83_0 : ∀ i : Fin 512, (left.states 83).mem "vto_copy_9" i.val=(right.states 73).mem "candidate_vto_copy_9" i.val := by
    intro i
    have lf := original_read M initial left (81 : Fin 290) 83 i.val (by decide) (by decide)
    change (left.states 83).mem "vto_copy_9" i.val=(left.states 82).mem "vto_copy_9" i.val at lf
    have rf := candidate_read M initial right (9 : Fin 290) 73 i.val (by decide) (by decide)
    change (right.states 73).mem "candidate_vto_copy_9" i.val=(right.states 10).mem "candidate_vto_copy_9" i.val at rf
    exact lf.trans ((v81 i).trans rf.symm)
  have v83 : ∀ i : Fin 512, (left.states 84).mem "vlerp_9" i.val=(right.states 74).mem "candidate_vlerp_9" i.val := by
    intro i
    exact pair83_same_run M (left.states 83) (right.states 73) (left.states 84) (right.states 74)
      (left.step (83 : Fin 290)) (right.step (73 : Fin 290)) d83_0 i
  have v84 : ∀ i : Fin 512, (left.states 85).mem "vmul_19" i.val=(right.states 106).mem "candidate_vmul_41" i.val := by
    intro i
    exact pair84_same_run M (left.states 84) (right.states 105) (left.states 85) (right.states 106)
      (left.step (84 : Fin 290)) (right.step (105 : Fin 290))  i
  have d85_0 : ∀ i : Fin 512, (left.states 85).mem "vmul_19" i.val=(right.states 137).mem "candidate_vmul_41" i.val := by
    intro i
    have lf := original_read M initial left (84 : Fin 290) 85 i.val (by decide) (by decide)
    change (left.states 85).mem "vmul_19" i.val=(left.states 85).mem "vmul_19" i.val at lf
    have rf := candidate_read M initial right (105 : Fin 290) 137 i.val (by decide) (by decide)
    change (right.states 137).mem "candidate_vmul_41" i.val=(right.states 106).mem "candidate_vmul_41" i.val at rf
    exact lf.trans ((v84 i).trans rf.symm)
  have d85_1 : ∀ i : Fin 512, (left.states 85).mem "vto_copy_9" i.val=(right.states 137).mem "candidate_vto_copy_9" i.val := by
    intro i
    have lf := original_read M initial left (81 : Fin 290) 85 i.val (by decide) (by decide)
    change (left.states 85).mem "vto_copy_9" i.val=(left.states 82).mem "vto_copy_9" i.val at lf
    have rf := candidate_read M initial right (9 : Fin 290) 137 i.val (by decide) (by decide)
    change (right.states 137).mem "candidate_vto_copy_9" i.val=(right.states 10).mem "candidate_vto_copy_9" i.val at rf
    exact lf.trans ((v81 i).trans rf.symm)
  have v85 : ∀ i : Fin 512, (left.states 86).mem "vaddcmul_9" i.val=(right.states 138).mem "candidate_vaddcmul_9" i.val := by
    intro i
    exact pair85_same_run M (left.states 85) (right.states 137) (left.states 86) (right.states 138)
      (left.step (85 : Fin 290)) (right.step (137 : Fin 290)) d85_0 d85_1 i
  have d86_0 : ∀ i : Fin 512, (left.states 86).mem "vaddcmul_9" i.val=(right.states 169).mem "candidate_vaddcmul_9" i.val := by
    intro i
    have lf := original_read M initial left (85 : Fin 290) 86 i.val (by decide) (by decide)
    change (left.states 86).mem "vaddcmul_9" i.val=(left.states 86).mem "vaddcmul_9" i.val at lf
    have rf := candidate_read M initial right (137 : Fin 290) 169 i.val (by decide) (by decide)
    change (right.states 169).mem "candidate_vaddcmul_9" i.val=(right.states 138).mem "candidate_vaddcmul_9" i.val at rf
    exact lf.trans ((v85 i).trans rf.symm)
  have v86 : ∀ i : Fin 512, (left.states 87).mem "vsqrt_9" i.val=(right.states 170).mem "candidate_vsqrt_9" i.val := by
    intro i
    exact pair86_same_run M (left.states 86) (right.states 169) (left.states 87) (right.states 170)
      (left.step (86 : Fin 290)) (right.step (169 : Fin 290)) d86_0 i
  have d87_0 : ∀ i : Fin 512, (left.states 87).mem "vsqrt_9" i.val=(right.states 201).mem "candidate_vsqrt_9" i.val := by
    intro i
    have lf := original_read M initial left (86 : Fin 290) 87 i.val (by decide) (by decide)
    change (left.states 87).mem "vsqrt_9" i.val=(left.states 87).mem "vsqrt_9" i.val at lf
    have rf := candidate_read M initial right (169 : Fin 290) 201 i.val (by decide) (by decide)
    change (right.states 201).mem "candidate_vsqrt_9" i.val=(right.states 170).mem "candidate_vsqrt_9" i.val at rf
    exact lf.trans ((v86 i).trans rf.symm)
  have v87 : ∀ i : Fin 512, (left.states 88).mem "vdiv_9" i.val=(right.states 202).mem "candidate_vdiv_9" i.val := by
    intro i
    exact pair87_same_run M (left.states 87) (right.states 201) (left.states 88) (right.states 202)
      (left.step (87 : Fin 290)) (right.step (201 : Fin 290)) d87_0 i
  have d88_0 : ∀ i : Fin 512, (left.states 88).mem "vdiv_9" i.val=(right.states 233).mem "candidate_vdiv_9" i.val := by
    intro i
    have lf := original_read M initial left (87 : Fin 290) 88 i.val (by decide) (by decide)
    change (left.states 88).mem "vdiv_9" i.val=(left.states 88).mem "vdiv_9" i.val at lf
    have rf := candidate_read M initial right (201 : Fin 290) 233 i.val (by decide) (by decide)
    change (right.states 233).mem "candidate_vdiv_9" i.val=(right.states 202).mem "candidate_vdiv_9" i.val at rf
    exact lf.trans ((v87 i).trans rf.symm)
  have v88 : ∀ i : Fin 512, (left.states 89).mem "vadd_9" i.val=(right.states 234).mem "candidate_vadd_9" i.val := by
    intro i
    exact pair88_same_run M (left.states 88) (right.states 233) (left.states 89) (right.states 234)
      (left.step (88 : Fin 290)) (right.step (233 : Fin 290)) d88_0 i
  have d89_0 : ∀ i : Fin 512, (left.states 89).mem "vmul_18" i.val=(right.states 265).mem "candidate_vmul_9" i.val := by
    intro i
    have lf := original_read M initial left (82 : Fin 290) 89 i.val (by decide) (by decide)
    change (left.states 89).mem "vmul_18" i.val=(left.states 83).mem "vmul_18" i.val at lf
    have rf := candidate_read M initial right (41 : Fin 290) 265 i.val (by decide) (by decide)
    change (right.states 265).mem "candidate_vmul_9" i.val=(right.states 42).mem "candidate_vmul_9" i.val at rf
    exact lf.trans ((v82 i).trans rf.symm)
  have d89_1 : ∀ i : Fin 512, (left.states 89).mem "vlerp_9" i.val=(right.states 265).mem "candidate_vlerp_9" i.val := by
    intro i
    have lf := original_read M initial left (83 : Fin 290) 89 i.val (by decide) (by decide)
    change (left.states 89).mem "vlerp_9" i.val=(left.states 84).mem "vlerp_9" i.val at lf
    have rf := candidate_read M initial right (73 : Fin 290) 265 i.val (by decide) (by decide)
    change (right.states 265).mem "candidate_vlerp_9" i.val=(right.states 74).mem "candidate_vlerp_9" i.val at rf
    exact lf.trans ((v83 i).trans rf.symm)
  have d89_2 : ∀ i : Fin 512, (left.states 89).mem "vadd_9" i.val=(right.states 265).mem "candidate_vadd_9" i.val := by
    intro i
    have lf := original_read M initial left (88 : Fin 290) 89 i.val (by decide) (by decide)
    change (left.states 89).mem "vadd_9" i.val=(left.states 89).mem "vadd_9" i.val at lf
    have rf := candidate_read M initial right (233 : Fin 290) 265 i.val (by decide) (by decide)
    change (right.states 265).mem "candidate_vadd_9" i.val=(right.states 234).mem "candidate_vadd_9" i.val at rf
    exact lf.trans ((v88 i).trans rf.symm)
  have v89 : ∀ i : Fin 512, (left.states 90).mem "vaddcdiv_9" i.val=(right.states 266).mem "candidate_vaddcdiv_9" i.val := by
    intro i
    exact pair89_same_run M (left.states 89) (right.states 265) (left.states 90) (right.states 266)
      (left.step (89 : Fin 290)) (right.step (265 : Fin 290)) d89_0 d89_1 d89_2 i
  have d90_0 : ∀ i : Fin 16384, (left.states 90).mem "input0" i.val=(right.states 10).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 90 i.val (by decide),
      candidate_input0_before M initial right 10 i.val (by decide)]
  have v90 : ∀ i : Fin 512, (left.states 91).mem "vto_copy_10" i.val=(right.states 11).mem "candidate_vto_copy_10" i.val := by
    intro i
    exact pair90_same_run M (left.states 90) (right.states 10) (left.states 91) (right.states 11)
      (left.step (90 : Fin 290)) (right.step (10 : Fin 290)) d90_0 i
  have d91_0 : ∀ i : Fin 16384, (left.states 91).mem "parameter0" i.val=(right.states 42).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 91 i.val (by decide),
      candidate_parameter0_before M initial right 42 i.val (by decide)]
  have v91 : ∀ i : Fin 512, (left.states 92).mem "vmul_20" i.val=(right.states 43).mem "candidate_vmul_10" i.val := by
    intro i
    exact pair91_same_run M (left.states 91) (right.states 42) (left.states 92) (right.states 43)
      (left.step (91 : Fin 290)) (right.step (42 : Fin 290)) d91_0 i
  have d92_0 : ∀ i : Fin 512, (left.states 92).mem "vto_copy_10" i.val=(right.states 74).mem "candidate_vto_copy_10" i.val := by
    intro i
    have lf := original_read M initial left (90 : Fin 290) 92 i.val (by decide) (by decide)
    change (left.states 92).mem "vto_copy_10" i.val=(left.states 91).mem "vto_copy_10" i.val at lf
    have rf := candidate_read M initial right (10 : Fin 290) 74 i.val (by decide) (by decide)
    change (right.states 74).mem "candidate_vto_copy_10" i.val=(right.states 11).mem "candidate_vto_copy_10" i.val at rf
    exact lf.trans ((v90 i).trans rf.symm)
  have v92 : ∀ i : Fin 512, (left.states 93).mem "vlerp_10" i.val=(right.states 75).mem "candidate_vlerp_10" i.val := by
    intro i
    exact pair92_same_run M (left.states 92) (right.states 74) (left.states 93) (right.states 75)
      (left.step (92 : Fin 290)) (right.step (74 : Fin 290)) d92_0 i
  have v93 : ∀ i : Fin 512, (left.states 94).mem "vmul_21" i.val=(right.states 107).mem "candidate_vmul_42" i.val := by
    intro i
    exact pair93_same_run M (left.states 93) (right.states 106) (left.states 94) (right.states 107)
      (left.step (93 : Fin 290)) (right.step (106 : Fin 290))  i
  have d94_0 : ∀ i : Fin 512, (left.states 94).mem "vmul_21" i.val=(right.states 138).mem "candidate_vmul_42" i.val := by
    intro i
    have lf := original_read M initial left (93 : Fin 290) 94 i.val (by decide) (by decide)
    change (left.states 94).mem "vmul_21" i.val=(left.states 94).mem "vmul_21" i.val at lf
    have rf := candidate_read M initial right (106 : Fin 290) 138 i.val (by decide) (by decide)
    change (right.states 138).mem "candidate_vmul_42" i.val=(right.states 107).mem "candidate_vmul_42" i.val at rf
    exact lf.trans ((v93 i).trans rf.symm)
  have d94_1 : ∀ i : Fin 512, (left.states 94).mem "vto_copy_10" i.val=(right.states 138).mem "candidate_vto_copy_10" i.val := by
    intro i
    have lf := original_read M initial left (90 : Fin 290) 94 i.val (by decide) (by decide)
    change (left.states 94).mem "vto_copy_10" i.val=(left.states 91).mem "vto_copy_10" i.val at lf
    have rf := candidate_read M initial right (10 : Fin 290) 138 i.val (by decide) (by decide)
    change (right.states 138).mem "candidate_vto_copy_10" i.val=(right.states 11).mem "candidate_vto_copy_10" i.val at rf
    exact lf.trans ((v90 i).trans rf.symm)
  have v94 : ∀ i : Fin 512, (left.states 95).mem "vaddcmul_10" i.val=(right.states 139).mem "candidate_vaddcmul_10" i.val := by
    intro i
    exact pair94_same_run M (left.states 94) (right.states 138) (left.states 95) (right.states 139)
      (left.step (94 : Fin 290)) (right.step (138 : Fin 290)) d94_0 d94_1 i
  have d95_0 : ∀ i : Fin 512, (left.states 95).mem "vaddcmul_10" i.val=(right.states 170).mem "candidate_vaddcmul_10" i.val := by
    intro i
    have lf := original_read M initial left (94 : Fin 290) 95 i.val (by decide) (by decide)
    change (left.states 95).mem "vaddcmul_10" i.val=(left.states 95).mem "vaddcmul_10" i.val at lf
    have rf := candidate_read M initial right (138 : Fin 290) 170 i.val (by decide) (by decide)
    change (right.states 170).mem "candidate_vaddcmul_10" i.val=(right.states 139).mem "candidate_vaddcmul_10" i.val at rf
    exact lf.trans ((v94 i).trans rf.symm)
  have v95 : ∀ i : Fin 512, (left.states 96).mem "vsqrt_10" i.val=(right.states 171).mem "candidate_vsqrt_10" i.val := by
    intro i
    exact pair95_same_run M (left.states 95) (right.states 170) (left.states 96) (right.states 171)
      (left.step (95 : Fin 290)) (right.step (170 : Fin 290)) d95_0 i
  have d96_0 : ∀ i : Fin 512, (left.states 96).mem "vsqrt_10" i.val=(right.states 202).mem "candidate_vsqrt_10" i.val := by
    intro i
    have lf := original_read M initial left (95 : Fin 290) 96 i.val (by decide) (by decide)
    change (left.states 96).mem "vsqrt_10" i.val=(left.states 96).mem "vsqrt_10" i.val at lf
    have rf := candidate_read M initial right (170 : Fin 290) 202 i.val (by decide) (by decide)
    change (right.states 202).mem "candidate_vsqrt_10" i.val=(right.states 171).mem "candidate_vsqrt_10" i.val at rf
    exact lf.trans ((v95 i).trans rf.symm)
  have v96 : ∀ i : Fin 512, (left.states 97).mem "vdiv_10" i.val=(right.states 203).mem "candidate_vdiv_10" i.val := by
    intro i
    exact pair96_same_run M (left.states 96) (right.states 202) (left.states 97) (right.states 203)
      (left.step (96 : Fin 290)) (right.step (202 : Fin 290)) d96_0 i
  have d97_0 : ∀ i : Fin 512, (left.states 97).mem "vdiv_10" i.val=(right.states 234).mem "candidate_vdiv_10" i.val := by
    intro i
    have lf := original_read M initial left (96 : Fin 290) 97 i.val (by decide) (by decide)
    change (left.states 97).mem "vdiv_10" i.val=(left.states 97).mem "vdiv_10" i.val at lf
    have rf := candidate_read M initial right (202 : Fin 290) 234 i.val (by decide) (by decide)
    change (right.states 234).mem "candidate_vdiv_10" i.val=(right.states 203).mem "candidate_vdiv_10" i.val at rf
    exact lf.trans ((v96 i).trans rf.symm)
  have v97 : ∀ i : Fin 512, (left.states 98).mem "vadd_10" i.val=(right.states 235).mem "candidate_vadd_10" i.val := by
    intro i
    exact pair97_same_run M (left.states 97) (right.states 234) (left.states 98) (right.states 235)
      (left.step (97 : Fin 290)) (right.step (234 : Fin 290)) d97_0 i
  have d98_0 : ∀ i : Fin 512, (left.states 98).mem "vmul_20" i.val=(right.states 266).mem "candidate_vmul_10" i.val := by
    intro i
    have lf := original_read M initial left (91 : Fin 290) 98 i.val (by decide) (by decide)
    change (left.states 98).mem "vmul_20" i.val=(left.states 92).mem "vmul_20" i.val at lf
    have rf := candidate_read M initial right (42 : Fin 290) 266 i.val (by decide) (by decide)
    change (right.states 266).mem "candidate_vmul_10" i.val=(right.states 43).mem "candidate_vmul_10" i.val at rf
    exact lf.trans ((v91 i).trans rf.symm)
  have d98_1 : ∀ i : Fin 512, (left.states 98).mem "vlerp_10" i.val=(right.states 266).mem "candidate_vlerp_10" i.val := by
    intro i
    have lf := original_read M initial left (92 : Fin 290) 98 i.val (by decide) (by decide)
    change (left.states 98).mem "vlerp_10" i.val=(left.states 93).mem "vlerp_10" i.val at lf
    have rf := candidate_read M initial right (74 : Fin 290) 266 i.val (by decide) (by decide)
    change (right.states 266).mem "candidate_vlerp_10" i.val=(right.states 75).mem "candidate_vlerp_10" i.val at rf
    exact lf.trans ((v92 i).trans rf.symm)
  have d98_2 : ∀ i : Fin 512, (left.states 98).mem "vadd_10" i.val=(right.states 266).mem "candidate_vadd_10" i.val := by
    intro i
    have lf := original_read M initial left (97 : Fin 290) 98 i.val (by decide) (by decide)
    change (left.states 98).mem "vadd_10" i.val=(left.states 98).mem "vadd_10" i.val at lf
    have rf := candidate_read M initial right (234 : Fin 290) 266 i.val (by decide) (by decide)
    change (right.states 266).mem "candidate_vadd_10" i.val=(right.states 235).mem "candidate_vadd_10" i.val at rf
    exact lf.trans ((v97 i).trans rf.symm)
  have v98 : ∀ i : Fin 512, (left.states 99).mem "vaddcdiv_10" i.val=(right.states 267).mem "candidate_vaddcdiv_10" i.val := by
    intro i
    exact pair98_same_run M (left.states 98) (right.states 266) (left.states 99) (right.states 267)
      (left.step (98 : Fin 290)) (right.step (266 : Fin 290)) d98_0 d98_1 d98_2 i
  have d99_0 : ∀ i : Fin 16384, (left.states 99).mem "input0" i.val=(right.states 11).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 99 i.val (by decide),
      candidate_input0_before M initial right 11 i.val (by decide)]
  have v99 : ∀ i : Fin 512, (left.states 100).mem "vto_copy_11" i.val=(right.states 12).mem "candidate_vto_copy_11" i.val := by
    intro i
    exact pair99_same_run M (left.states 99) (right.states 11) (left.states 100) (right.states 12)
      (left.step (99 : Fin 290)) (right.step (11 : Fin 290)) d99_0 i
  have d100_0 : ∀ i : Fin 16384, (left.states 100).mem "parameter0" i.val=(right.states 43).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 100 i.val (by decide),
      candidate_parameter0_before M initial right 43 i.val (by decide)]
  have v100 : ∀ i : Fin 512, (left.states 101).mem "vmul_22" i.val=(right.states 44).mem "candidate_vmul_11" i.val := by
    intro i
    exact pair100_same_run M (left.states 100) (right.states 43) (left.states 101) (right.states 44)
      (left.step (100 : Fin 290)) (right.step (43 : Fin 290)) d100_0 i
  have d101_0 : ∀ i : Fin 512, (left.states 101).mem "vto_copy_11" i.val=(right.states 75).mem "candidate_vto_copy_11" i.val := by
    intro i
    have lf := original_read M initial left (99 : Fin 290) 101 i.val (by decide) (by decide)
    change (left.states 101).mem "vto_copy_11" i.val=(left.states 100).mem "vto_copy_11" i.val at lf
    have rf := candidate_read M initial right (11 : Fin 290) 75 i.val (by decide) (by decide)
    change (right.states 75).mem "candidate_vto_copy_11" i.val=(right.states 12).mem "candidate_vto_copy_11" i.val at rf
    exact lf.trans ((v99 i).trans rf.symm)
  have v101 : ∀ i : Fin 512, (left.states 102).mem "vlerp_11" i.val=(right.states 76).mem "candidate_vlerp_11" i.val := by
    intro i
    exact pair101_same_run M (left.states 101) (right.states 75) (left.states 102) (right.states 76)
      (left.step (101 : Fin 290)) (right.step (75 : Fin 290)) d101_0 i
  have v102 : ∀ i : Fin 512, (left.states 103).mem "vmul_23" i.val=(right.states 108).mem "candidate_vmul_43" i.val := by
    intro i
    exact pair102_same_run M (left.states 102) (right.states 107) (left.states 103) (right.states 108)
      (left.step (102 : Fin 290)) (right.step (107 : Fin 290))  i
  have d103_0 : ∀ i : Fin 512, (left.states 103).mem "vmul_23" i.val=(right.states 139).mem "candidate_vmul_43" i.val := by
    intro i
    have lf := original_read M initial left (102 : Fin 290) 103 i.val (by decide) (by decide)
    change (left.states 103).mem "vmul_23" i.val=(left.states 103).mem "vmul_23" i.val at lf
    have rf := candidate_read M initial right (107 : Fin 290) 139 i.val (by decide) (by decide)
    change (right.states 139).mem "candidate_vmul_43" i.val=(right.states 108).mem "candidate_vmul_43" i.val at rf
    exact lf.trans ((v102 i).trans rf.symm)
  have d103_1 : ∀ i : Fin 512, (left.states 103).mem "vto_copy_11" i.val=(right.states 139).mem "candidate_vto_copy_11" i.val := by
    intro i
    have lf := original_read M initial left (99 : Fin 290) 103 i.val (by decide) (by decide)
    change (left.states 103).mem "vto_copy_11" i.val=(left.states 100).mem "vto_copy_11" i.val at lf
    have rf := candidate_read M initial right (11 : Fin 290) 139 i.val (by decide) (by decide)
    change (right.states 139).mem "candidate_vto_copy_11" i.val=(right.states 12).mem "candidate_vto_copy_11" i.val at rf
    exact lf.trans ((v99 i).trans rf.symm)
  have v103 : ∀ i : Fin 512, (left.states 104).mem "vaddcmul_11" i.val=(right.states 140).mem "candidate_vaddcmul_11" i.val := by
    intro i
    exact pair103_same_run M (left.states 103) (right.states 139) (left.states 104) (right.states 140)
      (left.step (103 : Fin 290)) (right.step (139 : Fin 290)) d103_0 d103_1 i
  have d104_0 : ∀ i : Fin 512, (left.states 104).mem "vaddcmul_11" i.val=(right.states 171).mem "candidate_vaddcmul_11" i.val := by
    intro i
    have lf := original_read M initial left (103 : Fin 290) 104 i.val (by decide) (by decide)
    change (left.states 104).mem "vaddcmul_11" i.val=(left.states 104).mem "vaddcmul_11" i.val at lf
    have rf := candidate_read M initial right (139 : Fin 290) 171 i.val (by decide) (by decide)
    change (right.states 171).mem "candidate_vaddcmul_11" i.val=(right.states 140).mem "candidate_vaddcmul_11" i.val at rf
    exact lf.trans ((v103 i).trans rf.symm)
  have v104 : ∀ i : Fin 512, (left.states 105).mem "vsqrt_11" i.val=(right.states 172).mem "candidate_vsqrt_11" i.val := by
    intro i
    exact pair104_same_run M (left.states 104) (right.states 171) (left.states 105) (right.states 172)
      (left.step (104 : Fin 290)) (right.step (171 : Fin 290)) d104_0 i
  have d105_0 : ∀ i : Fin 512, (left.states 105).mem "vsqrt_11" i.val=(right.states 203).mem "candidate_vsqrt_11" i.val := by
    intro i
    have lf := original_read M initial left (104 : Fin 290) 105 i.val (by decide) (by decide)
    change (left.states 105).mem "vsqrt_11" i.val=(left.states 105).mem "vsqrt_11" i.val at lf
    have rf := candidate_read M initial right (171 : Fin 290) 203 i.val (by decide) (by decide)
    change (right.states 203).mem "candidate_vsqrt_11" i.val=(right.states 172).mem "candidate_vsqrt_11" i.val at rf
    exact lf.trans ((v104 i).trans rf.symm)
  have v105 : ∀ i : Fin 512, (left.states 106).mem "vdiv_11" i.val=(right.states 204).mem "candidate_vdiv_11" i.val := by
    intro i
    exact pair105_same_run M (left.states 105) (right.states 203) (left.states 106) (right.states 204)
      (left.step (105 : Fin 290)) (right.step (203 : Fin 290)) d105_0 i
  have d106_0 : ∀ i : Fin 512, (left.states 106).mem "vdiv_11" i.val=(right.states 235).mem "candidate_vdiv_11" i.val := by
    intro i
    have lf := original_read M initial left (105 : Fin 290) 106 i.val (by decide) (by decide)
    change (left.states 106).mem "vdiv_11" i.val=(left.states 106).mem "vdiv_11" i.val at lf
    have rf := candidate_read M initial right (203 : Fin 290) 235 i.val (by decide) (by decide)
    change (right.states 235).mem "candidate_vdiv_11" i.val=(right.states 204).mem "candidate_vdiv_11" i.val at rf
    exact lf.trans ((v105 i).trans rf.symm)
  have v106 : ∀ i : Fin 512, (left.states 107).mem "vadd_11" i.val=(right.states 236).mem "candidate_vadd_11" i.val := by
    intro i
    exact pair106_same_run M (left.states 106) (right.states 235) (left.states 107) (right.states 236)
      (left.step (106 : Fin 290)) (right.step (235 : Fin 290)) d106_0 i
  have d107_0 : ∀ i : Fin 512, (left.states 107).mem "vmul_22" i.val=(right.states 267).mem "candidate_vmul_11" i.val := by
    intro i
    have lf := original_read M initial left (100 : Fin 290) 107 i.val (by decide) (by decide)
    change (left.states 107).mem "vmul_22" i.val=(left.states 101).mem "vmul_22" i.val at lf
    have rf := candidate_read M initial right (43 : Fin 290) 267 i.val (by decide) (by decide)
    change (right.states 267).mem "candidate_vmul_11" i.val=(right.states 44).mem "candidate_vmul_11" i.val at rf
    exact lf.trans ((v100 i).trans rf.symm)
  have d107_1 : ∀ i : Fin 512, (left.states 107).mem "vlerp_11" i.val=(right.states 267).mem "candidate_vlerp_11" i.val := by
    intro i
    have lf := original_read M initial left (101 : Fin 290) 107 i.val (by decide) (by decide)
    change (left.states 107).mem "vlerp_11" i.val=(left.states 102).mem "vlerp_11" i.val at lf
    have rf := candidate_read M initial right (75 : Fin 290) 267 i.val (by decide) (by decide)
    change (right.states 267).mem "candidate_vlerp_11" i.val=(right.states 76).mem "candidate_vlerp_11" i.val at rf
    exact lf.trans ((v101 i).trans rf.symm)
  have d107_2 : ∀ i : Fin 512, (left.states 107).mem "vadd_11" i.val=(right.states 267).mem "candidate_vadd_11" i.val := by
    intro i
    have lf := original_read M initial left (106 : Fin 290) 107 i.val (by decide) (by decide)
    change (left.states 107).mem "vadd_11" i.val=(left.states 107).mem "vadd_11" i.val at lf
    have rf := candidate_read M initial right (235 : Fin 290) 267 i.val (by decide) (by decide)
    change (right.states 267).mem "candidate_vadd_11" i.val=(right.states 236).mem "candidate_vadd_11" i.val at rf
    exact lf.trans ((v106 i).trans rf.symm)
  have v107 : ∀ i : Fin 512, (left.states 108).mem "vaddcdiv_11" i.val=(right.states 268).mem "candidate_vaddcdiv_11" i.val := by
    intro i
    exact pair107_same_run M (left.states 107) (right.states 267) (left.states 108) (right.states 268)
      (left.step (107 : Fin 290)) (right.step (267 : Fin 290)) d107_0 d107_1 d107_2 i
  have d108_0 : ∀ i : Fin 16384, (left.states 108).mem "input0" i.val=(right.states 12).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 108 i.val (by decide),
      candidate_input0_before M initial right 12 i.val (by decide)]
  have v108 : ∀ i : Fin 512, (left.states 109).mem "vto_copy_12" i.val=(right.states 13).mem "candidate_vto_copy_12" i.val := by
    intro i
    exact pair108_same_run M (left.states 108) (right.states 12) (left.states 109) (right.states 13)
      (left.step (108 : Fin 290)) (right.step (12 : Fin 290)) d108_0 i
  have d109_0 : ∀ i : Fin 16384, (left.states 109).mem "parameter0" i.val=(right.states 44).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 109 i.val (by decide),
      candidate_parameter0_before M initial right 44 i.val (by decide)]
  have v109 : ∀ i : Fin 512, (left.states 110).mem "vmul_24" i.val=(right.states 45).mem "candidate_vmul_12" i.val := by
    intro i
    exact pair109_same_run M (left.states 109) (right.states 44) (left.states 110) (right.states 45)
      (left.step (109 : Fin 290)) (right.step (44 : Fin 290)) d109_0 i
  have d110_0 : ∀ i : Fin 512, (left.states 110).mem "vto_copy_12" i.val=(right.states 76).mem "candidate_vto_copy_12" i.val := by
    intro i
    have lf := original_read M initial left (108 : Fin 290) 110 i.val (by decide) (by decide)
    change (left.states 110).mem "vto_copy_12" i.val=(left.states 109).mem "vto_copy_12" i.val at lf
    have rf := candidate_read M initial right (12 : Fin 290) 76 i.val (by decide) (by decide)
    change (right.states 76).mem "candidate_vto_copy_12" i.val=(right.states 13).mem "candidate_vto_copy_12" i.val at rf
    exact lf.trans ((v108 i).trans rf.symm)
  have v110 : ∀ i : Fin 512, (left.states 111).mem "vlerp_12" i.val=(right.states 77).mem "candidate_vlerp_12" i.val := by
    intro i
    exact pair110_same_run M (left.states 110) (right.states 76) (left.states 111) (right.states 77)
      (left.step (110 : Fin 290)) (right.step (76 : Fin 290)) d110_0 i
  have v111 : ∀ i : Fin 512, (left.states 112).mem "vmul_25" i.val=(right.states 109).mem "candidate_vmul_44" i.val := by
    intro i
    exact pair111_same_run M (left.states 111) (right.states 108) (left.states 112) (right.states 109)
      (left.step (111 : Fin 290)) (right.step (108 : Fin 290))  i
  have d112_0 : ∀ i : Fin 512, (left.states 112).mem "vmul_25" i.val=(right.states 140).mem "candidate_vmul_44" i.val := by
    intro i
    have lf := original_read M initial left (111 : Fin 290) 112 i.val (by decide) (by decide)
    change (left.states 112).mem "vmul_25" i.val=(left.states 112).mem "vmul_25" i.val at lf
    have rf := candidate_read M initial right (108 : Fin 290) 140 i.val (by decide) (by decide)
    change (right.states 140).mem "candidate_vmul_44" i.val=(right.states 109).mem "candidate_vmul_44" i.val at rf
    exact lf.trans ((v111 i).trans rf.symm)
  have d112_1 : ∀ i : Fin 512, (left.states 112).mem "vto_copy_12" i.val=(right.states 140).mem "candidate_vto_copy_12" i.val := by
    intro i
    have lf := original_read M initial left (108 : Fin 290) 112 i.val (by decide) (by decide)
    change (left.states 112).mem "vto_copy_12" i.val=(left.states 109).mem "vto_copy_12" i.val at lf
    have rf := candidate_read M initial right (12 : Fin 290) 140 i.val (by decide) (by decide)
    change (right.states 140).mem "candidate_vto_copy_12" i.val=(right.states 13).mem "candidate_vto_copy_12" i.val at rf
    exact lf.trans ((v108 i).trans rf.symm)
  have v112 : ∀ i : Fin 512, (left.states 113).mem "vaddcmul_12" i.val=(right.states 141).mem "candidate_vaddcmul_12" i.val := by
    intro i
    exact pair112_same_run M (left.states 112) (right.states 140) (left.states 113) (right.states 141)
      (left.step (112 : Fin 290)) (right.step (140 : Fin 290)) d112_0 d112_1 i
  have d113_0 : ∀ i : Fin 512, (left.states 113).mem "vaddcmul_12" i.val=(right.states 172).mem "candidate_vaddcmul_12" i.val := by
    intro i
    have lf := original_read M initial left (112 : Fin 290) 113 i.val (by decide) (by decide)
    change (left.states 113).mem "vaddcmul_12" i.val=(left.states 113).mem "vaddcmul_12" i.val at lf
    have rf := candidate_read M initial right (140 : Fin 290) 172 i.val (by decide) (by decide)
    change (right.states 172).mem "candidate_vaddcmul_12" i.val=(right.states 141).mem "candidate_vaddcmul_12" i.val at rf
    exact lf.trans ((v112 i).trans rf.symm)
  have v113 : ∀ i : Fin 512, (left.states 114).mem "vsqrt_12" i.val=(right.states 173).mem "candidate_vsqrt_12" i.val := by
    intro i
    exact pair113_same_run M (left.states 113) (right.states 172) (left.states 114) (right.states 173)
      (left.step (113 : Fin 290)) (right.step (172 : Fin 290)) d113_0 i
  have d114_0 : ∀ i : Fin 512, (left.states 114).mem "vsqrt_12" i.val=(right.states 204).mem "candidate_vsqrt_12" i.val := by
    intro i
    have lf := original_read M initial left (113 : Fin 290) 114 i.val (by decide) (by decide)
    change (left.states 114).mem "vsqrt_12" i.val=(left.states 114).mem "vsqrt_12" i.val at lf
    have rf := candidate_read M initial right (172 : Fin 290) 204 i.val (by decide) (by decide)
    change (right.states 204).mem "candidate_vsqrt_12" i.val=(right.states 173).mem "candidate_vsqrt_12" i.val at rf
    exact lf.trans ((v113 i).trans rf.symm)
  have v114 : ∀ i : Fin 512, (left.states 115).mem "vdiv_12" i.val=(right.states 205).mem "candidate_vdiv_12" i.val := by
    intro i
    exact pair114_same_run M (left.states 114) (right.states 204) (left.states 115) (right.states 205)
      (left.step (114 : Fin 290)) (right.step (204 : Fin 290)) d114_0 i
  have d115_0 : ∀ i : Fin 512, (left.states 115).mem "vdiv_12" i.val=(right.states 236).mem "candidate_vdiv_12" i.val := by
    intro i
    have lf := original_read M initial left (114 : Fin 290) 115 i.val (by decide) (by decide)
    change (left.states 115).mem "vdiv_12" i.val=(left.states 115).mem "vdiv_12" i.val at lf
    have rf := candidate_read M initial right (204 : Fin 290) 236 i.val (by decide) (by decide)
    change (right.states 236).mem "candidate_vdiv_12" i.val=(right.states 205).mem "candidate_vdiv_12" i.val at rf
    exact lf.trans ((v114 i).trans rf.symm)
  have v115 : ∀ i : Fin 512, (left.states 116).mem "vadd_12" i.val=(right.states 237).mem "candidate_vadd_12" i.val := by
    intro i
    exact pair115_same_run M (left.states 115) (right.states 236) (left.states 116) (right.states 237)
      (left.step (115 : Fin 290)) (right.step (236 : Fin 290)) d115_0 i
  have d116_0 : ∀ i : Fin 512, (left.states 116).mem "vmul_24" i.val=(right.states 268).mem "candidate_vmul_12" i.val := by
    intro i
    have lf := original_read M initial left (109 : Fin 290) 116 i.val (by decide) (by decide)
    change (left.states 116).mem "vmul_24" i.val=(left.states 110).mem "vmul_24" i.val at lf
    have rf := candidate_read M initial right (44 : Fin 290) 268 i.val (by decide) (by decide)
    change (right.states 268).mem "candidate_vmul_12" i.val=(right.states 45).mem "candidate_vmul_12" i.val at rf
    exact lf.trans ((v109 i).trans rf.symm)
  have d116_1 : ∀ i : Fin 512, (left.states 116).mem "vlerp_12" i.val=(right.states 268).mem "candidate_vlerp_12" i.val := by
    intro i
    have lf := original_read M initial left (110 : Fin 290) 116 i.val (by decide) (by decide)
    change (left.states 116).mem "vlerp_12" i.val=(left.states 111).mem "vlerp_12" i.val at lf
    have rf := candidate_read M initial right (76 : Fin 290) 268 i.val (by decide) (by decide)
    change (right.states 268).mem "candidate_vlerp_12" i.val=(right.states 77).mem "candidate_vlerp_12" i.val at rf
    exact lf.trans ((v110 i).trans rf.symm)
  have d116_2 : ∀ i : Fin 512, (left.states 116).mem "vadd_12" i.val=(right.states 268).mem "candidate_vadd_12" i.val := by
    intro i
    have lf := original_read M initial left (115 : Fin 290) 116 i.val (by decide) (by decide)
    change (left.states 116).mem "vadd_12" i.val=(left.states 116).mem "vadd_12" i.val at lf
    have rf := candidate_read M initial right (236 : Fin 290) 268 i.val (by decide) (by decide)
    change (right.states 268).mem "candidate_vadd_12" i.val=(right.states 237).mem "candidate_vadd_12" i.val at rf
    exact lf.trans ((v115 i).trans rf.symm)
  have v116 : ∀ i : Fin 512, (left.states 117).mem "vaddcdiv_12" i.val=(right.states 269).mem "candidate_vaddcdiv_12" i.val := by
    intro i
    exact pair116_same_run M (left.states 116) (right.states 268) (left.states 117) (right.states 269)
      (left.step (116 : Fin 290)) (right.step (268 : Fin 290)) d116_0 d116_1 d116_2 i
  have d117_0 : ∀ i : Fin 16384, (left.states 117).mem "input0" i.val=(right.states 13).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 117 i.val (by decide),
      candidate_input0_before M initial right 13 i.val (by decide)]
  have v117 : ∀ i : Fin 512, (left.states 118).mem "vto_copy_13" i.val=(right.states 14).mem "candidate_vto_copy_13" i.val := by
    intro i
    exact pair117_same_run M (left.states 117) (right.states 13) (left.states 118) (right.states 14)
      (left.step (117 : Fin 290)) (right.step (13 : Fin 290)) d117_0 i
  have d118_0 : ∀ i : Fin 16384, (left.states 118).mem "parameter0" i.val=(right.states 45).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 118 i.val (by decide),
      candidate_parameter0_before M initial right 45 i.val (by decide)]
  have v118 : ∀ i : Fin 512, (left.states 119).mem "vmul_26" i.val=(right.states 46).mem "candidate_vmul_13" i.val := by
    intro i
    exact pair118_same_run M (left.states 118) (right.states 45) (left.states 119) (right.states 46)
      (left.step (118 : Fin 290)) (right.step (45 : Fin 290)) d118_0 i
  have d119_0 : ∀ i : Fin 512, (left.states 119).mem "vto_copy_13" i.val=(right.states 77).mem "candidate_vto_copy_13" i.val := by
    intro i
    have lf := original_read M initial left (117 : Fin 290) 119 i.val (by decide) (by decide)
    change (left.states 119).mem "vto_copy_13" i.val=(left.states 118).mem "vto_copy_13" i.val at lf
    have rf := candidate_read M initial right (13 : Fin 290) 77 i.val (by decide) (by decide)
    change (right.states 77).mem "candidate_vto_copy_13" i.val=(right.states 14).mem "candidate_vto_copy_13" i.val at rf
    exact lf.trans ((v117 i).trans rf.symm)
  have v119 : ∀ i : Fin 512, (left.states 120).mem "vlerp_13" i.val=(right.states 78).mem "candidate_vlerp_13" i.val := by
    intro i
    exact pair119_same_run M (left.states 119) (right.states 77) (left.states 120) (right.states 78)
      (left.step (119 : Fin 290)) (right.step (77 : Fin 290)) d119_0 i
  have v120 : ∀ i : Fin 512, (left.states 121).mem "vmul_27" i.val=(right.states 110).mem "candidate_vmul_45" i.val := by
    intro i
    exact pair120_same_run M (left.states 120) (right.states 109) (left.states 121) (right.states 110)
      (left.step (120 : Fin 290)) (right.step (109 : Fin 290))  i
  have d121_0 : ∀ i : Fin 512, (left.states 121).mem "vmul_27" i.val=(right.states 141).mem "candidate_vmul_45" i.val := by
    intro i
    have lf := original_read M initial left (120 : Fin 290) 121 i.val (by decide) (by decide)
    change (left.states 121).mem "vmul_27" i.val=(left.states 121).mem "vmul_27" i.val at lf
    have rf := candidate_read M initial right (109 : Fin 290) 141 i.val (by decide) (by decide)
    change (right.states 141).mem "candidate_vmul_45" i.val=(right.states 110).mem "candidate_vmul_45" i.val at rf
    exact lf.trans ((v120 i).trans rf.symm)
  have d121_1 : ∀ i : Fin 512, (left.states 121).mem "vto_copy_13" i.val=(right.states 141).mem "candidate_vto_copy_13" i.val := by
    intro i
    have lf := original_read M initial left (117 : Fin 290) 121 i.val (by decide) (by decide)
    change (left.states 121).mem "vto_copy_13" i.val=(left.states 118).mem "vto_copy_13" i.val at lf
    have rf := candidate_read M initial right (13 : Fin 290) 141 i.val (by decide) (by decide)
    change (right.states 141).mem "candidate_vto_copy_13" i.val=(right.states 14).mem "candidate_vto_copy_13" i.val at rf
    exact lf.trans ((v117 i).trans rf.symm)
  have v121 : ∀ i : Fin 512, (left.states 122).mem "vaddcmul_13" i.val=(right.states 142).mem "candidate_vaddcmul_13" i.val := by
    intro i
    exact pair121_same_run M (left.states 121) (right.states 141) (left.states 122) (right.states 142)
      (left.step (121 : Fin 290)) (right.step (141 : Fin 290)) d121_0 d121_1 i
  have d122_0 : ∀ i : Fin 512, (left.states 122).mem "vaddcmul_13" i.val=(right.states 173).mem "candidate_vaddcmul_13" i.val := by
    intro i
    have lf := original_read M initial left (121 : Fin 290) 122 i.val (by decide) (by decide)
    change (left.states 122).mem "vaddcmul_13" i.val=(left.states 122).mem "vaddcmul_13" i.val at lf
    have rf := candidate_read M initial right (141 : Fin 290) 173 i.val (by decide) (by decide)
    change (right.states 173).mem "candidate_vaddcmul_13" i.val=(right.states 142).mem "candidate_vaddcmul_13" i.val at rf
    exact lf.trans ((v121 i).trans rf.symm)
  have v122 : ∀ i : Fin 512, (left.states 123).mem "vsqrt_13" i.val=(right.states 174).mem "candidate_vsqrt_13" i.val := by
    intro i
    exact pair122_same_run M (left.states 122) (right.states 173) (left.states 123) (right.states 174)
      (left.step (122 : Fin 290)) (right.step (173 : Fin 290)) d122_0 i
  have d123_0 : ∀ i : Fin 512, (left.states 123).mem "vsqrt_13" i.val=(right.states 205).mem "candidate_vsqrt_13" i.val := by
    intro i
    have lf := original_read M initial left (122 : Fin 290) 123 i.val (by decide) (by decide)
    change (left.states 123).mem "vsqrt_13" i.val=(left.states 123).mem "vsqrt_13" i.val at lf
    have rf := candidate_read M initial right (173 : Fin 290) 205 i.val (by decide) (by decide)
    change (right.states 205).mem "candidate_vsqrt_13" i.val=(right.states 174).mem "candidate_vsqrt_13" i.val at rf
    exact lf.trans ((v122 i).trans rf.symm)
  have v123 : ∀ i : Fin 512, (left.states 124).mem "vdiv_13" i.val=(right.states 206).mem "candidate_vdiv_13" i.val := by
    intro i
    exact pair123_same_run M (left.states 123) (right.states 205) (left.states 124) (right.states 206)
      (left.step (123 : Fin 290)) (right.step (205 : Fin 290)) d123_0 i
  have d124_0 : ∀ i : Fin 512, (left.states 124).mem "vdiv_13" i.val=(right.states 237).mem "candidate_vdiv_13" i.val := by
    intro i
    have lf := original_read M initial left (123 : Fin 290) 124 i.val (by decide) (by decide)
    change (left.states 124).mem "vdiv_13" i.val=(left.states 124).mem "vdiv_13" i.val at lf
    have rf := candidate_read M initial right (205 : Fin 290) 237 i.val (by decide) (by decide)
    change (right.states 237).mem "candidate_vdiv_13" i.val=(right.states 206).mem "candidate_vdiv_13" i.val at rf
    exact lf.trans ((v123 i).trans rf.symm)
  have v124 : ∀ i : Fin 512, (left.states 125).mem "vadd_13" i.val=(right.states 238).mem "candidate_vadd_13" i.val := by
    intro i
    exact pair124_same_run M (left.states 124) (right.states 237) (left.states 125) (right.states 238)
      (left.step (124 : Fin 290)) (right.step (237 : Fin 290)) d124_0 i
  have d125_0 : ∀ i : Fin 512, (left.states 125).mem "vmul_26" i.val=(right.states 269).mem "candidate_vmul_13" i.val := by
    intro i
    have lf := original_read M initial left (118 : Fin 290) 125 i.val (by decide) (by decide)
    change (left.states 125).mem "vmul_26" i.val=(left.states 119).mem "vmul_26" i.val at lf
    have rf := candidate_read M initial right (45 : Fin 290) 269 i.val (by decide) (by decide)
    change (right.states 269).mem "candidate_vmul_13" i.val=(right.states 46).mem "candidate_vmul_13" i.val at rf
    exact lf.trans ((v118 i).trans rf.symm)
  have d125_1 : ∀ i : Fin 512, (left.states 125).mem "vlerp_13" i.val=(right.states 269).mem "candidate_vlerp_13" i.val := by
    intro i
    have lf := original_read M initial left (119 : Fin 290) 125 i.val (by decide) (by decide)
    change (left.states 125).mem "vlerp_13" i.val=(left.states 120).mem "vlerp_13" i.val at lf
    have rf := candidate_read M initial right (77 : Fin 290) 269 i.val (by decide) (by decide)
    change (right.states 269).mem "candidate_vlerp_13" i.val=(right.states 78).mem "candidate_vlerp_13" i.val at rf
    exact lf.trans ((v119 i).trans rf.symm)
  have d125_2 : ∀ i : Fin 512, (left.states 125).mem "vadd_13" i.val=(right.states 269).mem "candidate_vadd_13" i.val := by
    intro i
    have lf := original_read M initial left (124 : Fin 290) 125 i.val (by decide) (by decide)
    change (left.states 125).mem "vadd_13" i.val=(left.states 125).mem "vadd_13" i.val at lf
    have rf := candidate_read M initial right (237 : Fin 290) 269 i.val (by decide) (by decide)
    change (right.states 269).mem "candidate_vadd_13" i.val=(right.states 238).mem "candidate_vadd_13" i.val at rf
    exact lf.trans ((v124 i).trans rf.symm)
  have v125 : ∀ i : Fin 512, (left.states 126).mem "vaddcdiv_13" i.val=(right.states 270).mem "candidate_vaddcdiv_13" i.val := by
    intro i
    exact pair125_same_run M (left.states 125) (right.states 269) (left.states 126) (right.states 270)
      (left.step (125 : Fin 290)) (right.step (269 : Fin 290)) d125_0 d125_1 d125_2 i
  have d126_0 : ∀ i : Fin 16384, (left.states 126).mem "input0" i.val=(right.states 14).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 126 i.val (by decide),
      candidate_input0_before M initial right 14 i.val (by decide)]
  have v126 : ∀ i : Fin 512, (left.states 127).mem "vto_copy_14" i.val=(right.states 15).mem "candidate_vto_copy_14" i.val := by
    intro i
    exact pair126_same_run M (left.states 126) (right.states 14) (left.states 127) (right.states 15)
      (left.step (126 : Fin 290)) (right.step (14 : Fin 290)) d126_0 i
  have d127_0 : ∀ i : Fin 16384, (left.states 127).mem "parameter0" i.val=(right.states 46).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 127 i.val (by decide),
      candidate_parameter0_before M initial right 46 i.val (by decide)]
  have v127 : ∀ i : Fin 512, (left.states 128).mem "vmul_28" i.val=(right.states 47).mem "candidate_vmul_14" i.val := by
    intro i
    exact pair127_same_run M (left.states 127) (right.states 46) (left.states 128) (right.states 47)
      (left.step (127 : Fin 290)) (right.step (46 : Fin 290)) d127_0 i
  have d128_0 : ∀ i : Fin 512, (left.states 128).mem "vto_copy_14" i.val=(right.states 78).mem "candidate_vto_copy_14" i.val := by
    intro i
    have lf := original_read M initial left (126 : Fin 290) 128 i.val (by decide) (by decide)
    change (left.states 128).mem "vto_copy_14" i.val=(left.states 127).mem "vto_copy_14" i.val at lf
    have rf := candidate_read M initial right (14 : Fin 290) 78 i.val (by decide) (by decide)
    change (right.states 78).mem "candidate_vto_copy_14" i.val=(right.states 15).mem "candidate_vto_copy_14" i.val at rf
    exact lf.trans ((v126 i).trans rf.symm)
  have v128 : ∀ i : Fin 512, (left.states 129).mem "vlerp_14" i.val=(right.states 79).mem "candidate_vlerp_14" i.val := by
    intro i
    exact pair128_same_run M (left.states 128) (right.states 78) (left.states 129) (right.states 79)
      (left.step (128 : Fin 290)) (right.step (78 : Fin 290)) d128_0 i
  have v129 : ∀ i : Fin 512, (left.states 130).mem "vmul_29" i.val=(right.states 111).mem "candidate_vmul_46" i.val := by
    intro i
    exact pair129_same_run M (left.states 129) (right.states 110) (left.states 130) (right.states 111)
      (left.step (129 : Fin 290)) (right.step (110 : Fin 290))  i
  have d130_0 : ∀ i : Fin 512, (left.states 130).mem "vmul_29" i.val=(right.states 142).mem "candidate_vmul_46" i.val := by
    intro i
    have lf := original_read M initial left (129 : Fin 290) 130 i.val (by decide) (by decide)
    change (left.states 130).mem "vmul_29" i.val=(left.states 130).mem "vmul_29" i.val at lf
    have rf := candidate_read M initial right (110 : Fin 290) 142 i.val (by decide) (by decide)
    change (right.states 142).mem "candidate_vmul_46" i.val=(right.states 111).mem "candidate_vmul_46" i.val at rf
    exact lf.trans ((v129 i).trans rf.symm)
  have d130_1 : ∀ i : Fin 512, (left.states 130).mem "vto_copy_14" i.val=(right.states 142).mem "candidate_vto_copy_14" i.val := by
    intro i
    have lf := original_read M initial left (126 : Fin 290) 130 i.val (by decide) (by decide)
    change (left.states 130).mem "vto_copy_14" i.val=(left.states 127).mem "vto_copy_14" i.val at lf
    have rf := candidate_read M initial right (14 : Fin 290) 142 i.val (by decide) (by decide)
    change (right.states 142).mem "candidate_vto_copy_14" i.val=(right.states 15).mem "candidate_vto_copy_14" i.val at rf
    exact lf.trans ((v126 i).trans rf.symm)
  have v130 : ∀ i : Fin 512, (left.states 131).mem "vaddcmul_14" i.val=(right.states 143).mem "candidate_vaddcmul_14" i.val := by
    intro i
    exact pair130_same_run M (left.states 130) (right.states 142) (left.states 131) (right.states 143)
      (left.step (130 : Fin 290)) (right.step (142 : Fin 290)) d130_0 d130_1 i
  have d131_0 : ∀ i : Fin 512, (left.states 131).mem "vaddcmul_14" i.val=(right.states 174).mem "candidate_vaddcmul_14" i.val := by
    intro i
    have lf := original_read M initial left (130 : Fin 290) 131 i.val (by decide) (by decide)
    change (left.states 131).mem "vaddcmul_14" i.val=(left.states 131).mem "vaddcmul_14" i.val at lf
    have rf := candidate_read M initial right (142 : Fin 290) 174 i.val (by decide) (by decide)
    change (right.states 174).mem "candidate_vaddcmul_14" i.val=(right.states 143).mem "candidate_vaddcmul_14" i.val at rf
    exact lf.trans ((v130 i).trans rf.symm)
  have v131 : ∀ i : Fin 512, (left.states 132).mem "vsqrt_14" i.val=(right.states 175).mem "candidate_vsqrt_14" i.val := by
    intro i
    exact pair131_same_run M (left.states 131) (right.states 174) (left.states 132) (right.states 175)
      (left.step (131 : Fin 290)) (right.step (174 : Fin 290)) d131_0 i
  have d132_0 : ∀ i : Fin 512, (left.states 132).mem "vsqrt_14" i.val=(right.states 206).mem "candidate_vsqrt_14" i.val := by
    intro i
    have lf := original_read M initial left (131 : Fin 290) 132 i.val (by decide) (by decide)
    change (left.states 132).mem "vsqrt_14" i.val=(left.states 132).mem "vsqrt_14" i.val at lf
    have rf := candidate_read M initial right (174 : Fin 290) 206 i.val (by decide) (by decide)
    change (right.states 206).mem "candidate_vsqrt_14" i.val=(right.states 175).mem "candidate_vsqrt_14" i.val at rf
    exact lf.trans ((v131 i).trans rf.symm)
  have v132 : ∀ i : Fin 512, (left.states 133).mem "vdiv_14" i.val=(right.states 207).mem "candidate_vdiv_14" i.val := by
    intro i
    exact pair132_same_run M (left.states 132) (right.states 206) (left.states 133) (right.states 207)
      (left.step (132 : Fin 290)) (right.step (206 : Fin 290)) d132_0 i
  have d133_0 : ∀ i : Fin 512, (left.states 133).mem "vdiv_14" i.val=(right.states 238).mem "candidate_vdiv_14" i.val := by
    intro i
    have lf := original_read M initial left (132 : Fin 290) 133 i.val (by decide) (by decide)
    change (left.states 133).mem "vdiv_14" i.val=(left.states 133).mem "vdiv_14" i.val at lf
    have rf := candidate_read M initial right (206 : Fin 290) 238 i.val (by decide) (by decide)
    change (right.states 238).mem "candidate_vdiv_14" i.val=(right.states 207).mem "candidate_vdiv_14" i.val at rf
    exact lf.trans ((v132 i).trans rf.symm)
  have v133 : ∀ i : Fin 512, (left.states 134).mem "vadd_14" i.val=(right.states 239).mem "candidate_vadd_14" i.val := by
    intro i
    exact pair133_same_run M (left.states 133) (right.states 238) (left.states 134) (right.states 239)
      (left.step (133 : Fin 290)) (right.step (238 : Fin 290)) d133_0 i
  have d134_0 : ∀ i : Fin 512, (left.states 134).mem "vmul_28" i.val=(right.states 270).mem "candidate_vmul_14" i.val := by
    intro i
    have lf := original_read M initial left (127 : Fin 290) 134 i.val (by decide) (by decide)
    change (left.states 134).mem "vmul_28" i.val=(left.states 128).mem "vmul_28" i.val at lf
    have rf := candidate_read M initial right (46 : Fin 290) 270 i.val (by decide) (by decide)
    change (right.states 270).mem "candidate_vmul_14" i.val=(right.states 47).mem "candidate_vmul_14" i.val at rf
    exact lf.trans ((v127 i).trans rf.symm)
  have d134_1 : ∀ i : Fin 512, (left.states 134).mem "vlerp_14" i.val=(right.states 270).mem "candidate_vlerp_14" i.val := by
    intro i
    have lf := original_read M initial left (128 : Fin 290) 134 i.val (by decide) (by decide)
    change (left.states 134).mem "vlerp_14" i.val=(left.states 129).mem "vlerp_14" i.val at lf
    have rf := candidate_read M initial right (78 : Fin 290) 270 i.val (by decide) (by decide)
    change (right.states 270).mem "candidate_vlerp_14" i.val=(right.states 79).mem "candidate_vlerp_14" i.val at rf
    exact lf.trans ((v128 i).trans rf.symm)
  have d134_2 : ∀ i : Fin 512, (left.states 134).mem "vadd_14" i.val=(right.states 270).mem "candidate_vadd_14" i.val := by
    intro i
    have lf := original_read M initial left (133 : Fin 290) 134 i.val (by decide) (by decide)
    change (left.states 134).mem "vadd_14" i.val=(left.states 134).mem "vadd_14" i.val at lf
    have rf := candidate_read M initial right (238 : Fin 290) 270 i.val (by decide) (by decide)
    change (right.states 270).mem "candidate_vadd_14" i.val=(right.states 239).mem "candidate_vadd_14" i.val at rf
    exact lf.trans ((v133 i).trans rf.symm)
  have v134 : ∀ i : Fin 512, (left.states 135).mem "vaddcdiv_14" i.val=(right.states 271).mem "candidate_vaddcdiv_14" i.val := by
    intro i
    exact pair134_same_run M (left.states 134) (right.states 270) (left.states 135) (right.states 271)
      (left.step (134 : Fin 290)) (right.step (270 : Fin 290)) d134_0 d134_1 d134_2 i
  have d135_0 : ∀ i : Fin 16384, (left.states 135).mem "input0" i.val=(right.states 15).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 135 i.val (by decide),
      candidate_input0_before M initial right 15 i.val (by decide)]
  have v135 : ∀ i : Fin 512, (left.states 136).mem "vto_copy_15" i.val=(right.states 16).mem "candidate_vto_copy_15" i.val := by
    intro i
    exact pair135_same_run M (left.states 135) (right.states 15) (left.states 136) (right.states 16)
      (left.step (135 : Fin 290)) (right.step (15 : Fin 290)) d135_0 i
  have d136_0 : ∀ i : Fin 16384, (left.states 136).mem "parameter0" i.val=(right.states 47).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 136 i.val (by decide),
      candidate_parameter0_before M initial right 47 i.val (by decide)]
  have v136 : ∀ i : Fin 512, (left.states 137).mem "vmul_30" i.val=(right.states 48).mem "candidate_vmul_15" i.val := by
    intro i
    exact pair136_same_run M (left.states 136) (right.states 47) (left.states 137) (right.states 48)
      (left.step (136 : Fin 290)) (right.step (47 : Fin 290)) d136_0 i
  have d137_0 : ∀ i : Fin 512, (left.states 137).mem "vto_copy_15" i.val=(right.states 79).mem "candidate_vto_copy_15" i.val := by
    intro i
    have lf := original_read M initial left (135 : Fin 290) 137 i.val (by decide) (by decide)
    change (left.states 137).mem "vto_copy_15" i.val=(left.states 136).mem "vto_copy_15" i.val at lf
    have rf := candidate_read M initial right (15 : Fin 290) 79 i.val (by decide) (by decide)
    change (right.states 79).mem "candidate_vto_copy_15" i.val=(right.states 16).mem "candidate_vto_copy_15" i.val at rf
    exact lf.trans ((v135 i).trans rf.symm)
  have v137 : ∀ i : Fin 512, (left.states 138).mem "vlerp_15" i.val=(right.states 80).mem "candidate_vlerp_15" i.val := by
    intro i
    exact pair137_same_run M (left.states 137) (right.states 79) (left.states 138) (right.states 80)
      (left.step (137 : Fin 290)) (right.step (79 : Fin 290)) d137_0 i
  have v138 : ∀ i : Fin 512, (left.states 139).mem "vmul_31" i.val=(right.states 112).mem "candidate_vmul_47" i.val := by
    intro i
    exact pair138_same_run M (left.states 138) (right.states 111) (left.states 139) (right.states 112)
      (left.step (138 : Fin 290)) (right.step (111 : Fin 290))  i
  have d139_0 : ∀ i : Fin 512, (left.states 139).mem "vmul_31" i.val=(right.states 143).mem "candidate_vmul_47" i.val := by
    intro i
    have lf := original_read M initial left (138 : Fin 290) 139 i.val (by decide) (by decide)
    change (left.states 139).mem "vmul_31" i.val=(left.states 139).mem "vmul_31" i.val at lf
    have rf := candidate_read M initial right (111 : Fin 290) 143 i.val (by decide) (by decide)
    change (right.states 143).mem "candidate_vmul_47" i.val=(right.states 112).mem "candidate_vmul_47" i.val at rf
    exact lf.trans ((v138 i).trans rf.symm)
  have d139_1 : ∀ i : Fin 512, (left.states 139).mem "vto_copy_15" i.val=(right.states 143).mem "candidate_vto_copy_15" i.val := by
    intro i
    have lf := original_read M initial left (135 : Fin 290) 139 i.val (by decide) (by decide)
    change (left.states 139).mem "vto_copy_15" i.val=(left.states 136).mem "vto_copy_15" i.val at lf
    have rf := candidate_read M initial right (15 : Fin 290) 143 i.val (by decide) (by decide)
    change (right.states 143).mem "candidate_vto_copy_15" i.val=(right.states 16).mem "candidate_vto_copy_15" i.val at rf
    exact lf.trans ((v135 i).trans rf.symm)
  have v139 : ∀ i : Fin 512, (left.states 140).mem "vaddcmul_15" i.val=(right.states 144).mem "candidate_vaddcmul_15" i.val := by
    intro i
    exact pair139_same_run M (left.states 139) (right.states 143) (left.states 140) (right.states 144)
      (left.step (139 : Fin 290)) (right.step (143 : Fin 290)) d139_0 d139_1 i
  have d140_0 : ∀ i : Fin 512, (left.states 140).mem "vaddcmul_15" i.val=(right.states 175).mem "candidate_vaddcmul_15" i.val := by
    intro i
    have lf := original_read M initial left (139 : Fin 290) 140 i.val (by decide) (by decide)
    change (left.states 140).mem "vaddcmul_15" i.val=(left.states 140).mem "vaddcmul_15" i.val at lf
    have rf := candidate_read M initial right (143 : Fin 290) 175 i.val (by decide) (by decide)
    change (right.states 175).mem "candidate_vaddcmul_15" i.val=(right.states 144).mem "candidate_vaddcmul_15" i.val at rf
    exact lf.trans ((v139 i).trans rf.symm)
  have v140 : ∀ i : Fin 512, (left.states 141).mem "vsqrt_15" i.val=(right.states 176).mem "candidate_vsqrt_15" i.val := by
    intro i
    exact pair140_same_run M (left.states 140) (right.states 175) (left.states 141) (right.states 176)
      (left.step (140 : Fin 290)) (right.step (175 : Fin 290)) d140_0 i
  have d141_0 : ∀ i : Fin 512, (left.states 141).mem "vsqrt_15" i.val=(right.states 207).mem "candidate_vsqrt_15" i.val := by
    intro i
    have lf := original_read M initial left (140 : Fin 290) 141 i.val (by decide) (by decide)
    change (left.states 141).mem "vsqrt_15" i.val=(left.states 141).mem "vsqrt_15" i.val at lf
    have rf := candidate_read M initial right (175 : Fin 290) 207 i.val (by decide) (by decide)
    change (right.states 207).mem "candidate_vsqrt_15" i.val=(right.states 176).mem "candidate_vsqrt_15" i.val at rf
    exact lf.trans ((v140 i).trans rf.symm)
  have v141 : ∀ i : Fin 512, (left.states 142).mem "vdiv_15" i.val=(right.states 208).mem "candidate_vdiv_15" i.val := by
    intro i
    exact pair141_same_run M (left.states 141) (right.states 207) (left.states 142) (right.states 208)
      (left.step (141 : Fin 290)) (right.step (207 : Fin 290)) d141_0 i
  have d142_0 : ∀ i : Fin 512, (left.states 142).mem "vdiv_15" i.val=(right.states 239).mem "candidate_vdiv_15" i.val := by
    intro i
    have lf := original_read M initial left (141 : Fin 290) 142 i.val (by decide) (by decide)
    change (left.states 142).mem "vdiv_15" i.val=(left.states 142).mem "vdiv_15" i.val at lf
    have rf := candidate_read M initial right (207 : Fin 290) 239 i.val (by decide) (by decide)
    change (right.states 239).mem "candidate_vdiv_15" i.val=(right.states 208).mem "candidate_vdiv_15" i.val at rf
    exact lf.trans ((v141 i).trans rf.symm)
  have v142 : ∀ i : Fin 512, (left.states 143).mem "vadd_15" i.val=(right.states 240).mem "candidate_vadd_15" i.val := by
    intro i
    exact pair142_same_run M (left.states 142) (right.states 239) (left.states 143) (right.states 240)
      (left.step (142 : Fin 290)) (right.step (239 : Fin 290)) d142_0 i
  have d143_0 : ∀ i : Fin 512, (left.states 143).mem "vmul_30" i.val=(right.states 271).mem "candidate_vmul_15" i.val := by
    intro i
    have lf := original_read M initial left (136 : Fin 290) 143 i.val (by decide) (by decide)
    change (left.states 143).mem "vmul_30" i.val=(left.states 137).mem "vmul_30" i.val at lf
    have rf := candidate_read M initial right (47 : Fin 290) 271 i.val (by decide) (by decide)
    change (right.states 271).mem "candidate_vmul_15" i.val=(right.states 48).mem "candidate_vmul_15" i.val at rf
    exact lf.trans ((v136 i).trans rf.symm)
  have d143_1 : ∀ i : Fin 512, (left.states 143).mem "vlerp_15" i.val=(right.states 271).mem "candidate_vlerp_15" i.val := by
    intro i
    have lf := original_read M initial left (137 : Fin 290) 143 i.val (by decide) (by decide)
    change (left.states 143).mem "vlerp_15" i.val=(left.states 138).mem "vlerp_15" i.val at lf
    have rf := candidate_read M initial right (79 : Fin 290) 271 i.val (by decide) (by decide)
    change (right.states 271).mem "candidate_vlerp_15" i.val=(right.states 80).mem "candidate_vlerp_15" i.val at rf
    exact lf.trans ((v137 i).trans rf.symm)
  have d143_2 : ∀ i : Fin 512, (left.states 143).mem "vadd_15" i.val=(right.states 271).mem "candidate_vadd_15" i.val := by
    intro i
    have lf := original_read M initial left (142 : Fin 290) 143 i.val (by decide) (by decide)
    change (left.states 143).mem "vadd_15" i.val=(left.states 143).mem "vadd_15" i.val at lf
    have rf := candidate_read M initial right (239 : Fin 290) 271 i.val (by decide) (by decide)
    change (right.states 271).mem "candidate_vadd_15" i.val=(right.states 240).mem "candidate_vadd_15" i.val at rf
    exact lf.trans ((v142 i).trans rf.symm)
  have v143 : ∀ i : Fin 512, (left.states 144).mem "vaddcdiv_15" i.val=(right.states 272).mem "candidate_vaddcdiv_15" i.val := by
    intro i
    exact pair143_same_run M (left.states 143) (right.states 271) (left.states 144) (right.states 272)
      (left.step (143 : Fin 290)) (right.step (271 : Fin 290)) d143_0 d143_1 d143_2 i
  have d144_0 : ∀ i : Fin 16384, (left.states 144).mem "input0" i.val=(right.states 16).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 144 i.val (by decide),
      candidate_input0_before M initial right 16 i.val (by decide)]
  have v144 : ∀ i : Fin 512, (left.states 145).mem "vto_copy_16" i.val=(right.states 17).mem "candidate_vto_copy_16" i.val := by
    intro i
    exact pair144_same_run M (left.states 144) (right.states 16) (left.states 145) (right.states 17)
      (left.step (144 : Fin 290)) (right.step (16 : Fin 290)) d144_0 i
  have d145_0 : ∀ i : Fin 16384, (left.states 145).mem "parameter0" i.val=(right.states 48).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 145 i.val (by decide),
      candidate_parameter0_before M initial right 48 i.val (by decide)]
  have v145 : ∀ i : Fin 512, (left.states 146).mem "vmul_32" i.val=(right.states 49).mem "candidate_vmul_16" i.val := by
    intro i
    exact pair145_same_run M (left.states 145) (right.states 48) (left.states 146) (right.states 49)
      (left.step (145 : Fin 290)) (right.step (48 : Fin 290)) d145_0 i
  have d146_0 : ∀ i : Fin 512, (left.states 146).mem "vto_copy_16" i.val=(right.states 80).mem "candidate_vto_copy_16" i.val := by
    intro i
    have lf := original_read M initial left (144 : Fin 290) 146 i.val (by decide) (by decide)
    change (left.states 146).mem "vto_copy_16" i.val=(left.states 145).mem "vto_copy_16" i.val at lf
    have rf := candidate_read M initial right (16 : Fin 290) 80 i.val (by decide) (by decide)
    change (right.states 80).mem "candidate_vto_copy_16" i.val=(right.states 17).mem "candidate_vto_copy_16" i.val at rf
    exact lf.trans ((v144 i).trans rf.symm)
  have v146 : ∀ i : Fin 512, (left.states 147).mem "vlerp_16" i.val=(right.states 81).mem "candidate_vlerp_16" i.val := by
    intro i
    exact pair146_same_run M (left.states 146) (right.states 80) (left.states 147) (right.states 81)
      (left.step (146 : Fin 290)) (right.step (80 : Fin 290)) d146_0 i
  have v147 : ∀ i : Fin 512, (left.states 148).mem "vmul_33" i.val=(right.states 113).mem "candidate_vmul_48" i.val := by
    intro i
    exact pair147_same_run M (left.states 147) (right.states 112) (left.states 148) (right.states 113)
      (left.step (147 : Fin 290)) (right.step (112 : Fin 290))  i
  have d148_0 : ∀ i : Fin 512, (left.states 148).mem "vmul_33" i.val=(right.states 144).mem "candidate_vmul_48" i.val := by
    intro i
    have lf := original_read M initial left (147 : Fin 290) 148 i.val (by decide) (by decide)
    change (left.states 148).mem "vmul_33" i.val=(left.states 148).mem "vmul_33" i.val at lf
    have rf := candidate_read M initial right (112 : Fin 290) 144 i.val (by decide) (by decide)
    change (right.states 144).mem "candidate_vmul_48" i.val=(right.states 113).mem "candidate_vmul_48" i.val at rf
    exact lf.trans ((v147 i).trans rf.symm)
  have d148_1 : ∀ i : Fin 512, (left.states 148).mem "vto_copy_16" i.val=(right.states 144).mem "candidate_vto_copy_16" i.val := by
    intro i
    have lf := original_read M initial left (144 : Fin 290) 148 i.val (by decide) (by decide)
    change (left.states 148).mem "vto_copy_16" i.val=(left.states 145).mem "vto_copy_16" i.val at lf
    have rf := candidate_read M initial right (16 : Fin 290) 144 i.val (by decide) (by decide)
    change (right.states 144).mem "candidate_vto_copy_16" i.val=(right.states 17).mem "candidate_vto_copy_16" i.val at rf
    exact lf.trans ((v144 i).trans rf.symm)
  have v148 : ∀ i : Fin 512, (left.states 149).mem "vaddcmul_16" i.val=(right.states 145).mem "candidate_vaddcmul_16" i.val := by
    intro i
    exact pair148_same_run M (left.states 148) (right.states 144) (left.states 149) (right.states 145)
      (left.step (148 : Fin 290)) (right.step (144 : Fin 290)) d148_0 d148_1 i
  have d149_0 : ∀ i : Fin 512, (left.states 149).mem "vaddcmul_16" i.val=(right.states 176).mem "candidate_vaddcmul_16" i.val := by
    intro i
    have lf := original_read M initial left (148 : Fin 290) 149 i.val (by decide) (by decide)
    change (left.states 149).mem "vaddcmul_16" i.val=(left.states 149).mem "vaddcmul_16" i.val at lf
    have rf := candidate_read M initial right (144 : Fin 290) 176 i.val (by decide) (by decide)
    change (right.states 176).mem "candidate_vaddcmul_16" i.val=(right.states 145).mem "candidate_vaddcmul_16" i.val at rf
    exact lf.trans ((v148 i).trans rf.symm)
  have v149 : ∀ i : Fin 512, (left.states 150).mem "vsqrt_16" i.val=(right.states 177).mem "candidate_vsqrt_16" i.val := by
    intro i
    exact pair149_same_run M (left.states 149) (right.states 176) (left.states 150) (right.states 177)
      (left.step (149 : Fin 290)) (right.step (176 : Fin 290)) d149_0 i
  have d150_0 : ∀ i : Fin 512, (left.states 150).mem "vsqrt_16" i.val=(right.states 208).mem "candidate_vsqrt_16" i.val := by
    intro i
    have lf := original_read M initial left (149 : Fin 290) 150 i.val (by decide) (by decide)
    change (left.states 150).mem "vsqrt_16" i.val=(left.states 150).mem "vsqrt_16" i.val at lf
    have rf := candidate_read M initial right (176 : Fin 290) 208 i.val (by decide) (by decide)
    change (right.states 208).mem "candidate_vsqrt_16" i.val=(right.states 177).mem "candidate_vsqrt_16" i.val at rf
    exact lf.trans ((v149 i).trans rf.symm)
  have v150 : ∀ i : Fin 512, (left.states 151).mem "vdiv_16" i.val=(right.states 209).mem "candidate_vdiv_16" i.val := by
    intro i
    exact pair150_same_run M (left.states 150) (right.states 208) (left.states 151) (right.states 209)
      (left.step (150 : Fin 290)) (right.step (208 : Fin 290)) d150_0 i
  have d151_0 : ∀ i : Fin 512, (left.states 151).mem "vdiv_16" i.val=(right.states 240).mem "candidate_vdiv_16" i.val := by
    intro i
    have lf := original_read M initial left (150 : Fin 290) 151 i.val (by decide) (by decide)
    change (left.states 151).mem "vdiv_16" i.val=(left.states 151).mem "vdiv_16" i.val at lf
    have rf := candidate_read M initial right (208 : Fin 290) 240 i.val (by decide) (by decide)
    change (right.states 240).mem "candidate_vdiv_16" i.val=(right.states 209).mem "candidate_vdiv_16" i.val at rf
    exact lf.trans ((v150 i).trans rf.symm)
  have v151 : ∀ i : Fin 512, (left.states 152).mem "vadd_16" i.val=(right.states 241).mem "candidate_vadd_16" i.val := by
    intro i
    exact pair151_same_run M (left.states 151) (right.states 240) (left.states 152) (right.states 241)
      (left.step (151 : Fin 290)) (right.step (240 : Fin 290)) d151_0 i
  have d152_0 : ∀ i : Fin 512, (left.states 152).mem "vmul_32" i.val=(right.states 272).mem "candidate_vmul_16" i.val := by
    intro i
    have lf := original_read M initial left (145 : Fin 290) 152 i.val (by decide) (by decide)
    change (left.states 152).mem "vmul_32" i.val=(left.states 146).mem "vmul_32" i.val at lf
    have rf := candidate_read M initial right (48 : Fin 290) 272 i.val (by decide) (by decide)
    change (right.states 272).mem "candidate_vmul_16" i.val=(right.states 49).mem "candidate_vmul_16" i.val at rf
    exact lf.trans ((v145 i).trans rf.symm)
  have d152_1 : ∀ i : Fin 512, (left.states 152).mem "vlerp_16" i.val=(right.states 272).mem "candidate_vlerp_16" i.val := by
    intro i
    have lf := original_read M initial left (146 : Fin 290) 152 i.val (by decide) (by decide)
    change (left.states 152).mem "vlerp_16" i.val=(left.states 147).mem "vlerp_16" i.val at lf
    have rf := candidate_read M initial right (80 : Fin 290) 272 i.val (by decide) (by decide)
    change (right.states 272).mem "candidate_vlerp_16" i.val=(right.states 81).mem "candidate_vlerp_16" i.val at rf
    exact lf.trans ((v146 i).trans rf.symm)
  have d152_2 : ∀ i : Fin 512, (left.states 152).mem "vadd_16" i.val=(right.states 272).mem "candidate_vadd_16" i.val := by
    intro i
    have lf := original_read M initial left (151 : Fin 290) 152 i.val (by decide) (by decide)
    change (left.states 152).mem "vadd_16" i.val=(left.states 152).mem "vadd_16" i.val at lf
    have rf := candidate_read M initial right (240 : Fin 290) 272 i.val (by decide) (by decide)
    change (right.states 272).mem "candidate_vadd_16" i.val=(right.states 241).mem "candidate_vadd_16" i.val at rf
    exact lf.trans ((v151 i).trans rf.symm)
  have v152 : ∀ i : Fin 512, (left.states 153).mem "vaddcdiv_16" i.val=(right.states 273).mem "candidate_vaddcdiv_16" i.val := by
    intro i
    exact pair152_same_run M (left.states 152) (right.states 272) (left.states 153) (right.states 273)
      (left.step (152 : Fin 290)) (right.step (272 : Fin 290)) d152_0 d152_1 d152_2 i
  have d153_0 : ∀ i : Fin 16384, (left.states 153).mem "input0" i.val=(right.states 17).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 153 i.val (by decide),
      candidate_input0_before M initial right 17 i.val (by decide)]
  have v153 : ∀ i : Fin 512, (left.states 154).mem "vto_copy_17" i.val=(right.states 18).mem "candidate_vto_copy_17" i.val := by
    intro i
    exact pair153_same_run M (left.states 153) (right.states 17) (left.states 154) (right.states 18)
      (left.step (153 : Fin 290)) (right.step (17 : Fin 290)) d153_0 i
  have d154_0 : ∀ i : Fin 16384, (left.states 154).mem "parameter0" i.val=(right.states 49).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 154 i.val (by decide),
      candidate_parameter0_before M initial right 49 i.val (by decide)]
  have v154 : ∀ i : Fin 512, (left.states 155).mem "vmul_34" i.val=(right.states 50).mem "candidate_vmul_17" i.val := by
    intro i
    exact pair154_same_run M (left.states 154) (right.states 49) (left.states 155) (right.states 50)
      (left.step (154 : Fin 290)) (right.step (49 : Fin 290)) d154_0 i
  have d155_0 : ∀ i : Fin 512, (left.states 155).mem "vto_copy_17" i.val=(right.states 81).mem "candidate_vto_copy_17" i.val := by
    intro i
    have lf := original_read M initial left (153 : Fin 290) 155 i.val (by decide) (by decide)
    change (left.states 155).mem "vto_copy_17" i.val=(left.states 154).mem "vto_copy_17" i.val at lf
    have rf := candidate_read M initial right (17 : Fin 290) 81 i.val (by decide) (by decide)
    change (right.states 81).mem "candidate_vto_copy_17" i.val=(right.states 18).mem "candidate_vto_copy_17" i.val at rf
    exact lf.trans ((v153 i).trans rf.symm)
  have v155 : ∀ i : Fin 512, (left.states 156).mem "vlerp_17" i.val=(right.states 82).mem "candidate_vlerp_17" i.val := by
    intro i
    exact pair155_same_run M (left.states 155) (right.states 81) (left.states 156) (right.states 82)
      (left.step (155 : Fin 290)) (right.step (81 : Fin 290)) d155_0 i
  have v156 : ∀ i : Fin 512, (left.states 157).mem "vmul_35" i.val=(right.states 114).mem "candidate_vmul_49" i.val := by
    intro i
    exact pair156_same_run M (left.states 156) (right.states 113) (left.states 157) (right.states 114)
      (left.step (156 : Fin 290)) (right.step (113 : Fin 290))  i
  have d157_0 : ∀ i : Fin 512, (left.states 157).mem "vmul_35" i.val=(right.states 145).mem "candidate_vmul_49" i.val := by
    intro i
    have lf := original_read M initial left (156 : Fin 290) 157 i.val (by decide) (by decide)
    change (left.states 157).mem "vmul_35" i.val=(left.states 157).mem "vmul_35" i.val at lf
    have rf := candidate_read M initial right (113 : Fin 290) 145 i.val (by decide) (by decide)
    change (right.states 145).mem "candidate_vmul_49" i.val=(right.states 114).mem "candidate_vmul_49" i.val at rf
    exact lf.trans ((v156 i).trans rf.symm)
  have d157_1 : ∀ i : Fin 512, (left.states 157).mem "vto_copy_17" i.val=(right.states 145).mem "candidate_vto_copy_17" i.val := by
    intro i
    have lf := original_read M initial left (153 : Fin 290) 157 i.val (by decide) (by decide)
    change (left.states 157).mem "vto_copy_17" i.val=(left.states 154).mem "vto_copy_17" i.val at lf
    have rf := candidate_read M initial right (17 : Fin 290) 145 i.val (by decide) (by decide)
    change (right.states 145).mem "candidate_vto_copy_17" i.val=(right.states 18).mem "candidate_vto_copy_17" i.val at rf
    exact lf.trans ((v153 i).trans rf.symm)
  have v157 : ∀ i : Fin 512, (left.states 158).mem "vaddcmul_17" i.val=(right.states 146).mem "candidate_vaddcmul_17" i.val := by
    intro i
    exact pair157_same_run M (left.states 157) (right.states 145) (left.states 158) (right.states 146)
      (left.step (157 : Fin 290)) (right.step (145 : Fin 290)) d157_0 d157_1 i
  have d158_0 : ∀ i : Fin 512, (left.states 158).mem "vaddcmul_17" i.val=(right.states 177).mem "candidate_vaddcmul_17" i.val := by
    intro i
    have lf := original_read M initial left (157 : Fin 290) 158 i.val (by decide) (by decide)
    change (left.states 158).mem "vaddcmul_17" i.val=(left.states 158).mem "vaddcmul_17" i.val at lf
    have rf := candidate_read M initial right (145 : Fin 290) 177 i.val (by decide) (by decide)
    change (right.states 177).mem "candidate_vaddcmul_17" i.val=(right.states 146).mem "candidate_vaddcmul_17" i.val at rf
    exact lf.trans ((v157 i).trans rf.symm)
  have v158 : ∀ i : Fin 512, (left.states 159).mem "vsqrt_17" i.val=(right.states 178).mem "candidate_vsqrt_17" i.val := by
    intro i
    exact pair158_same_run M (left.states 158) (right.states 177) (left.states 159) (right.states 178)
      (left.step (158 : Fin 290)) (right.step (177 : Fin 290)) d158_0 i
  have d159_0 : ∀ i : Fin 512, (left.states 159).mem "vsqrt_17" i.val=(right.states 209).mem "candidate_vsqrt_17" i.val := by
    intro i
    have lf := original_read M initial left (158 : Fin 290) 159 i.val (by decide) (by decide)
    change (left.states 159).mem "vsqrt_17" i.val=(left.states 159).mem "vsqrt_17" i.val at lf
    have rf := candidate_read M initial right (177 : Fin 290) 209 i.val (by decide) (by decide)
    change (right.states 209).mem "candidate_vsqrt_17" i.val=(right.states 178).mem "candidate_vsqrt_17" i.val at rf
    exact lf.trans ((v158 i).trans rf.symm)
  have v159 : ∀ i : Fin 512, (left.states 160).mem "vdiv_17" i.val=(right.states 210).mem "candidate_vdiv_17" i.val := by
    intro i
    exact pair159_same_run M (left.states 159) (right.states 209) (left.states 160) (right.states 210)
      (left.step (159 : Fin 290)) (right.step (209 : Fin 290)) d159_0 i
  have d160_0 : ∀ i : Fin 512, (left.states 160).mem "vdiv_17" i.val=(right.states 241).mem "candidate_vdiv_17" i.val := by
    intro i
    have lf := original_read M initial left (159 : Fin 290) 160 i.val (by decide) (by decide)
    change (left.states 160).mem "vdiv_17" i.val=(left.states 160).mem "vdiv_17" i.val at lf
    have rf := candidate_read M initial right (209 : Fin 290) 241 i.val (by decide) (by decide)
    change (right.states 241).mem "candidate_vdiv_17" i.val=(right.states 210).mem "candidate_vdiv_17" i.val at rf
    exact lf.trans ((v159 i).trans rf.symm)
  have v160 : ∀ i : Fin 512, (left.states 161).mem "vadd_17" i.val=(right.states 242).mem "candidate_vadd_17" i.val := by
    intro i
    exact pair160_same_run M (left.states 160) (right.states 241) (left.states 161) (right.states 242)
      (left.step (160 : Fin 290)) (right.step (241 : Fin 290)) d160_0 i
  have d161_0 : ∀ i : Fin 512, (left.states 161).mem "vmul_34" i.val=(right.states 273).mem "candidate_vmul_17" i.val := by
    intro i
    have lf := original_read M initial left (154 : Fin 290) 161 i.val (by decide) (by decide)
    change (left.states 161).mem "vmul_34" i.val=(left.states 155).mem "vmul_34" i.val at lf
    have rf := candidate_read M initial right (49 : Fin 290) 273 i.val (by decide) (by decide)
    change (right.states 273).mem "candidate_vmul_17" i.val=(right.states 50).mem "candidate_vmul_17" i.val at rf
    exact lf.trans ((v154 i).trans rf.symm)
  have d161_1 : ∀ i : Fin 512, (left.states 161).mem "vlerp_17" i.val=(right.states 273).mem "candidate_vlerp_17" i.val := by
    intro i
    have lf := original_read M initial left (155 : Fin 290) 161 i.val (by decide) (by decide)
    change (left.states 161).mem "vlerp_17" i.val=(left.states 156).mem "vlerp_17" i.val at lf
    have rf := candidate_read M initial right (81 : Fin 290) 273 i.val (by decide) (by decide)
    change (right.states 273).mem "candidate_vlerp_17" i.val=(right.states 82).mem "candidate_vlerp_17" i.val at rf
    exact lf.trans ((v155 i).trans rf.symm)
  have d161_2 : ∀ i : Fin 512, (left.states 161).mem "vadd_17" i.val=(right.states 273).mem "candidate_vadd_17" i.val := by
    intro i
    have lf := original_read M initial left (160 : Fin 290) 161 i.val (by decide) (by decide)
    change (left.states 161).mem "vadd_17" i.val=(left.states 161).mem "vadd_17" i.val at lf
    have rf := candidate_read M initial right (241 : Fin 290) 273 i.val (by decide) (by decide)
    change (right.states 273).mem "candidate_vadd_17" i.val=(right.states 242).mem "candidate_vadd_17" i.val at rf
    exact lf.trans ((v160 i).trans rf.symm)
  have v161 : ∀ i : Fin 512, (left.states 162).mem "vaddcdiv_17" i.val=(right.states 274).mem "candidate_vaddcdiv_17" i.val := by
    intro i
    exact pair161_same_run M (left.states 161) (right.states 273) (left.states 162) (right.states 274)
      (left.step (161 : Fin 290)) (right.step (273 : Fin 290)) d161_0 d161_1 d161_2 i
  have d162_0 : ∀ i : Fin 16384, (left.states 162).mem "input0" i.val=(right.states 18).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 162 i.val (by decide),
      candidate_input0_before M initial right 18 i.val (by decide)]
  have v162 : ∀ i : Fin 512, (left.states 163).mem "vto_copy_18" i.val=(right.states 19).mem "candidate_vto_copy_18" i.val := by
    intro i
    exact pair162_same_run M (left.states 162) (right.states 18) (left.states 163) (right.states 19)
      (left.step (162 : Fin 290)) (right.step (18 : Fin 290)) d162_0 i
  have d163_0 : ∀ i : Fin 16384, (left.states 163).mem "parameter0" i.val=(right.states 50).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 163 i.val (by decide),
      candidate_parameter0_before M initial right 50 i.val (by decide)]
  have v163 : ∀ i : Fin 512, (left.states 164).mem "vmul_36" i.val=(right.states 51).mem "candidate_vmul_18" i.val := by
    intro i
    exact pair163_same_run M (left.states 163) (right.states 50) (left.states 164) (right.states 51)
      (left.step (163 : Fin 290)) (right.step (50 : Fin 290)) d163_0 i
  have d164_0 : ∀ i : Fin 512, (left.states 164).mem "vto_copy_18" i.val=(right.states 82).mem "candidate_vto_copy_18" i.val := by
    intro i
    have lf := original_read M initial left (162 : Fin 290) 164 i.val (by decide) (by decide)
    change (left.states 164).mem "vto_copy_18" i.val=(left.states 163).mem "vto_copy_18" i.val at lf
    have rf := candidate_read M initial right (18 : Fin 290) 82 i.val (by decide) (by decide)
    change (right.states 82).mem "candidate_vto_copy_18" i.val=(right.states 19).mem "candidate_vto_copy_18" i.val at rf
    exact lf.trans ((v162 i).trans rf.symm)
  have v164 : ∀ i : Fin 512, (left.states 165).mem "vlerp_18" i.val=(right.states 83).mem "candidate_vlerp_18" i.val := by
    intro i
    exact pair164_same_run M (left.states 164) (right.states 82) (left.states 165) (right.states 83)
      (left.step (164 : Fin 290)) (right.step (82 : Fin 290)) d164_0 i
  have v165 : ∀ i : Fin 512, (left.states 166).mem "vmul_37" i.val=(right.states 115).mem "candidate_vmul_50" i.val := by
    intro i
    exact pair165_same_run M (left.states 165) (right.states 114) (left.states 166) (right.states 115)
      (left.step (165 : Fin 290)) (right.step (114 : Fin 290))  i
  have d166_0 : ∀ i : Fin 512, (left.states 166).mem "vmul_37" i.val=(right.states 146).mem "candidate_vmul_50" i.val := by
    intro i
    have lf := original_read M initial left (165 : Fin 290) 166 i.val (by decide) (by decide)
    change (left.states 166).mem "vmul_37" i.val=(left.states 166).mem "vmul_37" i.val at lf
    have rf := candidate_read M initial right (114 : Fin 290) 146 i.val (by decide) (by decide)
    change (right.states 146).mem "candidate_vmul_50" i.val=(right.states 115).mem "candidate_vmul_50" i.val at rf
    exact lf.trans ((v165 i).trans rf.symm)
  have d166_1 : ∀ i : Fin 512, (left.states 166).mem "vto_copy_18" i.val=(right.states 146).mem "candidate_vto_copy_18" i.val := by
    intro i
    have lf := original_read M initial left (162 : Fin 290) 166 i.val (by decide) (by decide)
    change (left.states 166).mem "vto_copy_18" i.val=(left.states 163).mem "vto_copy_18" i.val at lf
    have rf := candidate_read M initial right (18 : Fin 290) 146 i.val (by decide) (by decide)
    change (right.states 146).mem "candidate_vto_copy_18" i.val=(right.states 19).mem "candidate_vto_copy_18" i.val at rf
    exact lf.trans ((v162 i).trans rf.symm)
  have v166 : ∀ i : Fin 512, (left.states 167).mem "vaddcmul_18" i.val=(right.states 147).mem "candidate_vaddcmul_18" i.val := by
    intro i
    exact pair166_same_run M (left.states 166) (right.states 146) (left.states 167) (right.states 147)
      (left.step (166 : Fin 290)) (right.step (146 : Fin 290)) d166_0 d166_1 i
  have d167_0 : ∀ i : Fin 512, (left.states 167).mem "vaddcmul_18" i.val=(right.states 178).mem "candidate_vaddcmul_18" i.val := by
    intro i
    have lf := original_read M initial left (166 : Fin 290) 167 i.val (by decide) (by decide)
    change (left.states 167).mem "vaddcmul_18" i.val=(left.states 167).mem "vaddcmul_18" i.val at lf
    have rf := candidate_read M initial right (146 : Fin 290) 178 i.val (by decide) (by decide)
    change (right.states 178).mem "candidate_vaddcmul_18" i.val=(right.states 147).mem "candidate_vaddcmul_18" i.val at rf
    exact lf.trans ((v166 i).trans rf.symm)
  have v167 : ∀ i : Fin 512, (left.states 168).mem "vsqrt_18" i.val=(right.states 179).mem "candidate_vsqrt_18" i.val := by
    intro i
    exact pair167_same_run M (left.states 167) (right.states 178) (left.states 168) (right.states 179)
      (left.step (167 : Fin 290)) (right.step (178 : Fin 290)) d167_0 i
  have d168_0 : ∀ i : Fin 512, (left.states 168).mem "vsqrt_18" i.val=(right.states 210).mem "candidate_vsqrt_18" i.val := by
    intro i
    have lf := original_read M initial left (167 : Fin 290) 168 i.val (by decide) (by decide)
    change (left.states 168).mem "vsqrt_18" i.val=(left.states 168).mem "vsqrt_18" i.val at lf
    have rf := candidate_read M initial right (178 : Fin 290) 210 i.val (by decide) (by decide)
    change (right.states 210).mem "candidate_vsqrt_18" i.val=(right.states 179).mem "candidate_vsqrt_18" i.val at rf
    exact lf.trans ((v167 i).trans rf.symm)
  have v168 : ∀ i : Fin 512, (left.states 169).mem "vdiv_18" i.val=(right.states 211).mem "candidate_vdiv_18" i.val := by
    intro i
    exact pair168_same_run M (left.states 168) (right.states 210) (left.states 169) (right.states 211)
      (left.step (168 : Fin 290)) (right.step (210 : Fin 290)) d168_0 i
  have d169_0 : ∀ i : Fin 512, (left.states 169).mem "vdiv_18" i.val=(right.states 242).mem "candidate_vdiv_18" i.val := by
    intro i
    have lf := original_read M initial left (168 : Fin 290) 169 i.val (by decide) (by decide)
    change (left.states 169).mem "vdiv_18" i.val=(left.states 169).mem "vdiv_18" i.val at lf
    have rf := candidate_read M initial right (210 : Fin 290) 242 i.val (by decide) (by decide)
    change (right.states 242).mem "candidate_vdiv_18" i.val=(right.states 211).mem "candidate_vdiv_18" i.val at rf
    exact lf.trans ((v168 i).trans rf.symm)
  have v169 : ∀ i : Fin 512, (left.states 170).mem "vadd_18" i.val=(right.states 243).mem "candidate_vadd_18" i.val := by
    intro i
    exact pair169_same_run M (left.states 169) (right.states 242) (left.states 170) (right.states 243)
      (left.step (169 : Fin 290)) (right.step (242 : Fin 290)) d169_0 i
  have d170_0 : ∀ i : Fin 512, (left.states 170).mem "vmul_36" i.val=(right.states 274).mem "candidate_vmul_18" i.val := by
    intro i
    have lf := original_read M initial left (163 : Fin 290) 170 i.val (by decide) (by decide)
    change (left.states 170).mem "vmul_36" i.val=(left.states 164).mem "vmul_36" i.val at lf
    have rf := candidate_read M initial right (50 : Fin 290) 274 i.val (by decide) (by decide)
    change (right.states 274).mem "candidate_vmul_18" i.val=(right.states 51).mem "candidate_vmul_18" i.val at rf
    exact lf.trans ((v163 i).trans rf.symm)
  have d170_1 : ∀ i : Fin 512, (left.states 170).mem "vlerp_18" i.val=(right.states 274).mem "candidate_vlerp_18" i.val := by
    intro i
    have lf := original_read M initial left (164 : Fin 290) 170 i.val (by decide) (by decide)
    change (left.states 170).mem "vlerp_18" i.val=(left.states 165).mem "vlerp_18" i.val at lf
    have rf := candidate_read M initial right (82 : Fin 290) 274 i.val (by decide) (by decide)
    change (right.states 274).mem "candidate_vlerp_18" i.val=(right.states 83).mem "candidate_vlerp_18" i.val at rf
    exact lf.trans ((v164 i).trans rf.symm)
  have d170_2 : ∀ i : Fin 512, (left.states 170).mem "vadd_18" i.val=(right.states 274).mem "candidate_vadd_18" i.val := by
    intro i
    have lf := original_read M initial left (169 : Fin 290) 170 i.val (by decide) (by decide)
    change (left.states 170).mem "vadd_18" i.val=(left.states 170).mem "vadd_18" i.val at lf
    have rf := candidate_read M initial right (242 : Fin 290) 274 i.val (by decide) (by decide)
    change (right.states 274).mem "candidate_vadd_18" i.val=(right.states 243).mem "candidate_vadd_18" i.val at rf
    exact lf.trans ((v169 i).trans rf.symm)
  have v170 : ∀ i : Fin 512, (left.states 171).mem "vaddcdiv_18" i.val=(right.states 275).mem "candidate_vaddcdiv_18" i.val := by
    intro i
    exact pair170_same_run M (left.states 170) (right.states 274) (left.states 171) (right.states 275)
      (left.step (170 : Fin 290)) (right.step (274 : Fin 290)) d170_0 d170_1 d170_2 i
  have d171_0 : ∀ i : Fin 16384, (left.states 171).mem "input0" i.val=(right.states 19).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 171 i.val (by decide),
      candidate_input0_before M initial right 19 i.val (by decide)]
  have v171 : ∀ i : Fin 512, (left.states 172).mem "vto_copy_19" i.val=(right.states 20).mem "candidate_vto_copy_19" i.val := by
    intro i
    exact pair171_same_run M (left.states 171) (right.states 19) (left.states 172) (right.states 20)
      (left.step (171 : Fin 290)) (right.step (19 : Fin 290)) d171_0 i
  have d172_0 : ∀ i : Fin 16384, (left.states 172).mem "parameter0" i.val=(right.states 51).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 172 i.val (by decide),
      candidate_parameter0_before M initial right 51 i.val (by decide)]
  have v172 : ∀ i : Fin 512, (left.states 173).mem "vmul_38" i.val=(right.states 52).mem "candidate_vmul_19" i.val := by
    intro i
    exact pair172_same_run M (left.states 172) (right.states 51) (left.states 173) (right.states 52)
      (left.step (172 : Fin 290)) (right.step (51 : Fin 290)) d172_0 i
  have d173_0 : ∀ i : Fin 512, (left.states 173).mem "vto_copy_19" i.val=(right.states 83).mem "candidate_vto_copy_19" i.val := by
    intro i
    have lf := original_read M initial left (171 : Fin 290) 173 i.val (by decide) (by decide)
    change (left.states 173).mem "vto_copy_19" i.val=(left.states 172).mem "vto_copy_19" i.val at lf
    have rf := candidate_read M initial right (19 : Fin 290) 83 i.val (by decide) (by decide)
    change (right.states 83).mem "candidate_vto_copy_19" i.val=(right.states 20).mem "candidate_vto_copy_19" i.val at rf
    exact lf.trans ((v171 i).trans rf.symm)
  have v173 : ∀ i : Fin 512, (left.states 174).mem "vlerp_19" i.val=(right.states 84).mem "candidate_vlerp_19" i.val := by
    intro i
    exact pair173_same_run M (left.states 173) (right.states 83) (left.states 174) (right.states 84)
      (left.step (173 : Fin 290)) (right.step (83 : Fin 290)) d173_0 i
  have v174 : ∀ i : Fin 512, (left.states 175).mem "vmul_39" i.val=(right.states 116).mem "candidate_vmul_51" i.val := by
    intro i
    exact pair174_same_run M (left.states 174) (right.states 115) (left.states 175) (right.states 116)
      (left.step (174 : Fin 290)) (right.step (115 : Fin 290))  i
  have d175_0 : ∀ i : Fin 512, (left.states 175).mem "vmul_39" i.val=(right.states 147).mem "candidate_vmul_51" i.val := by
    intro i
    have lf := original_read M initial left (174 : Fin 290) 175 i.val (by decide) (by decide)
    change (left.states 175).mem "vmul_39" i.val=(left.states 175).mem "vmul_39" i.val at lf
    have rf := candidate_read M initial right (115 : Fin 290) 147 i.val (by decide) (by decide)
    change (right.states 147).mem "candidate_vmul_51" i.val=(right.states 116).mem "candidate_vmul_51" i.val at rf
    exact lf.trans ((v174 i).trans rf.symm)
  have d175_1 : ∀ i : Fin 512, (left.states 175).mem "vto_copy_19" i.val=(right.states 147).mem "candidate_vto_copy_19" i.val := by
    intro i
    have lf := original_read M initial left (171 : Fin 290) 175 i.val (by decide) (by decide)
    change (left.states 175).mem "vto_copy_19" i.val=(left.states 172).mem "vto_copy_19" i.val at lf
    have rf := candidate_read M initial right (19 : Fin 290) 147 i.val (by decide) (by decide)
    change (right.states 147).mem "candidate_vto_copy_19" i.val=(right.states 20).mem "candidate_vto_copy_19" i.val at rf
    exact lf.trans ((v171 i).trans rf.symm)
  have v175 : ∀ i : Fin 512, (left.states 176).mem "vaddcmul_19" i.val=(right.states 148).mem "candidate_vaddcmul_19" i.val := by
    intro i
    exact pair175_same_run M (left.states 175) (right.states 147) (left.states 176) (right.states 148)
      (left.step (175 : Fin 290)) (right.step (147 : Fin 290)) d175_0 d175_1 i
  have d176_0 : ∀ i : Fin 512, (left.states 176).mem "vaddcmul_19" i.val=(right.states 179).mem "candidate_vaddcmul_19" i.val := by
    intro i
    have lf := original_read M initial left (175 : Fin 290) 176 i.val (by decide) (by decide)
    change (left.states 176).mem "vaddcmul_19" i.val=(left.states 176).mem "vaddcmul_19" i.val at lf
    have rf := candidate_read M initial right (147 : Fin 290) 179 i.val (by decide) (by decide)
    change (right.states 179).mem "candidate_vaddcmul_19" i.val=(right.states 148).mem "candidate_vaddcmul_19" i.val at rf
    exact lf.trans ((v175 i).trans rf.symm)
  have v176 : ∀ i : Fin 512, (left.states 177).mem "vsqrt_19" i.val=(right.states 180).mem "candidate_vsqrt_19" i.val := by
    intro i
    exact pair176_same_run M (left.states 176) (right.states 179) (left.states 177) (right.states 180)
      (left.step (176 : Fin 290)) (right.step (179 : Fin 290)) d176_0 i
  have d177_0 : ∀ i : Fin 512, (left.states 177).mem "vsqrt_19" i.val=(right.states 211).mem "candidate_vsqrt_19" i.val := by
    intro i
    have lf := original_read M initial left (176 : Fin 290) 177 i.val (by decide) (by decide)
    change (left.states 177).mem "vsqrt_19" i.val=(left.states 177).mem "vsqrt_19" i.val at lf
    have rf := candidate_read M initial right (179 : Fin 290) 211 i.val (by decide) (by decide)
    change (right.states 211).mem "candidate_vsqrt_19" i.val=(right.states 180).mem "candidate_vsqrt_19" i.val at rf
    exact lf.trans ((v176 i).trans rf.symm)
  have v177 : ∀ i : Fin 512, (left.states 178).mem "vdiv_19" i.val=(right.states 212).mem "candidate_vdiv_19" i.val := by
    intro i
    exact pair177_same_run M (left.states 177) (right.states 211) (left.states 178) (right.states 212)
      (left.step (177 : Fin 290)) (right.step (211 : Fin 290)) d177_0 i
  have d178_0 : ∀ i : Fin 512, (left.states 178).mem "vdiv_19" i.val=(right.states 243).mem "candidate_vdiv_19" i.val := by
    intro i
    have lf := original_read M initial left (177 : Fin 290) 178 i.val (by decide) (by decide)
    change (left.states 178).mem "vdiv_19" i.val=(left.states 178).mem "vdiv_19" i.val at lf
    have rf := candidate_read M initial right (211 : Fin 290) 243 i.val (by decide) (by decide)
    change (right.states 243).mem "candidate_vdiv_19" i.val=(right.states 212).mem "candidate_vdiv_19" i.val at rf
    exact lf.trans ((v177 i).trans rf.symm)
  have v178 : ∀ i : Fin 512, (left.states 179).mem "vadd_19" i.val=(right.states 244).mem "candidate_vadd_19" i.val := by
    intro i
    exact pair178_same_run M (left.states 178) (right.states 243) (left.states 179) (right.states 244)
      (left.step (178 : Fin 290)) (right.step (243 : Fin 290)) d178_0 i
  have d179_0 : ∀ i : Fin 512, (left.states 179).mem "vmul_38" i.val=(right.states 275).mem "candidate_vmul_19" i.val := by
    intro i
    have lf := original_read M initial left (172 : Fin 290) 179 i.val (by decide) (by decide)
    change (left.states 179).mem "vmul_38" i.val=(left.states 173).mem "vmul_38" i.val at lf
    have rf := candidate_read M initial right (51 : Fin 290) 275 i.val (by decide) (by decide)
    change (right.states 275).mem "candidate_vmul_19" i.val=(right.states 52).mem "candidate_vmul_19" i.val at rf
    exact lf.trans ((v172 i).trans rf.symm)
  have d179_1 : ∀ i : Fin 512, (left.states 179).mem "vlerp_19" i.val=(right.states 275).mem "candidate_vlerp_19" i.val := by
    intro i
    have lf := original_read M initial left (173 : Fin 290) 179 i.val (by decide) (by decide)
    change (left.states 179).mem "vlerp_19" i.val=(left.states 174).mem "vlerp_19" i.val at lf
    have rf := candidate_read M initial right (83 : Fin 290) 275 i.val (by decide) (by decide)
    change (right.states 275).mem "candidate_vlerp_19" i.val=(right.states 84).mem "candidate_vlerp_19" i.val at rf
    exact lf.trans ((v173 i).trans rf.symm)
  have d179_2 : ∀ i : Fin 512, (left.states 179).mem "vadd_19" i.val=(right.states 275).mem "candidate_vadd_19" i.val := by
    intro i
    have lf := original_read M initial left (178 : Fin 290) 179 i.val (by decide) (by decide)
    change (left.states 179).mem "vadd_19" i.val=(left.states 179).mem "vadd_19" i.val at lf
    have rf := candidate_read M initial right (243 : Fin 290) 275 i.val (by decide) (by decide)
    change (right.states 275).mem "candidate_vadd_19" i.val=(right.states 244).mem "candidate_vadd_19" i.val at rf
    exact lf.trans ((v178 i).trans rf.symm)
  have v179 : ∀ i : Fin 512, (left.states 180).mem "vaddcdiv_19" i.val=(right.states 276).mem "candidate_vaddcdiv_19" i.val := by
    intro i
    exact pair179_same_run M (left.states 179) (right.states 275) (left.states 180) (right.states 276)
      (left.step (179 : Fin 290)) (right.step (275 : Fin 290)) d179_0 d179_1 d179_2 i
  have d180_0 : ∀ i : Fin 16384, (left.states 180).mem "input0" i.val=(right.states 20).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 180 i.val (by decide),
      candidate_input0_before M initial right 20 i.val (by decide)]
  have v180 : ∀ i : Fin 512, (left.states 181).mem "vto_copy_20" i.val=(right.states 21).mem "candidate_vto_copy_20" i.val := by
    intro i
    exact pair180_same_run M (left.states 180) (right.states 20) (left.states 181) (right.states 21)
      (left.step (180 : Fin 290)) (right.step (20 : Fin 290)) d180_0 i
  have d181_0 : ∀ i : Fin 16384, (left.states 181).mem "parameter0" i.val=(right.states 52).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 181 i.val (by decide),
      candidate_parameter0_before M initial right 52 i.val (by decide)]
  have v181 : ∀ i : Fin 512, (left.states 182).mem "vmul_40" i.val=(right.states 53).mem "candidate_vmul_20" i.val := by
    intro i
    exact pair181_same_run M (left.states 181) (right.states 52) (left.states 182) (right.states 53)
      (left.step (181 : Fin 290)) (right.step (52 : Fin 290)) d181_0 i
  have d182_0 : ∀ i : Fin 512, (left.states 182).mem "vto_copy_20" i.val=(right.states 84).mem "candidate_vto_copy_20" i.val := by
    intro i
    have lf := original_read M initial left (180 : Fin 290) 182 i.val (by decide) (by decide)
    change (left.states 182).mem "vto_copy_20" i.val=(left.states 181).mem "vto_copy_20" i.val at lf
    have rf := candidate_read M initial right (20 : Fin 290) 84 i.val (by decide) (by decide)
    change (right.states 84).mem "candidate_vto_copy_20" i.val=(right.states 21).mem "candidate_vto_copy_20" i.val at rf
    exact lf.trans ((v180 i).trans rf.symm)
  have v182 : ∀ i : Fin 512, (left.states 183).mem "vlerp_20" i.val=(right.states 85).mem "candidate_vlerp_20" i.val := by
    intro i
    exact pair182_same_run M (left.states 182) (right.states 84) (left.states 183) (right.states 85)
      (left.step (182 : Fin 290)) (right.step (84 : Fin 290)) d182_0 i
  have v183 : ∀ i : Fin 512, (left.states 184).mem "vmul_41" i.val=(right.states 117).mem "candidate_vmul_52" i.val := by
    intro i
    exact pair183_same_run M (left.states 183) (right.states 116) (left.states 184) (right.states 117)
      (left.step (183 : Fin 290)) (right.step (116 : Fin 290))  i
  have d184_0 : ∀ i : Fin 512, (left.states 184).mem "vmul_41" i.val=(right.states 148).mem "candidate_vmul_52" i.val := by
    intro i
    have lf := original_read M initial left (183 : Fin 290) 184 i.val (by decide) (by decide)
    change (left.states 184).mem "vmul_41" i.val=(left.states 184).mem "vmul_41" i.val at lf
    have rf := candidate_read M initial right (116 : Fin 290) 148 i.val (by decide) (by decide)
    change (right.states 148).mem "candidate_vmul_52" i.val=(right.states 117).mem "candidate_vmul_52" i.val at rf
    exact lf.trans ((v183 i).trans rf.symm)
  have d184_1 : ∀ i : Fin 512, (left.states 184).mem "vto_copy_20" i.val=(right.states 148).mem "candidate_vto_copy_20" i.val := by
    intro i
    have lf := original_read M initial left (180 : Fin 290) 184 i.val (by decide) (by decide)
    change (left.states 184).mem "vto_copy_20" i.val=(left.states 181).mem "vto_copy_20" i.val at lf
    have rf := candidate_read M initial right (20 : Fin 290) 148 i.val (by decide) (by decide)
    change (right.states 148).mem "candidate_vto_copy_20" i.val=(right.states 21).mem "candidate_vto_copy_20" i.val at rf
    exact lf.trans ((v180 i).trans rf.symm)
  have v184 : ∀ i : Fin 512, (left.states 185).mem "vaddcmul_20" i.val=(right.states 149).mem "candidate_vaddcmul_20" i.val := by
    intro i
    exact pair184_same_run M (left.states 184) (right.states 148) (left.states 185) (right.states 149)
      (left.step (184 : Fin 290)) (right.step (148 : Fin 290)) d184_0 d184_1 i
  have d185_0 : ∀ i : Fin 512, (left.states 185).mem "vaddcmul_20" i.val=(right.states 180).mem "candidate_vaddcmul_20" i.val := by
    intro i
    have lf := original_read M initial left (184 : Fin 290) 185 i.val (by decide) (by decide)
    change (left.states 185).mem "vaddcmul_20" i.val=(left.states 185).mem "vaddcmul_20" i.val at lf
    have rf := candidate_read M initial right (148 : Fin 290) 180 i.val (by decide) (by decide)
    change (right.states 180).mem "candidate_vaddcmul_20" i.val=(right.states 149).mem "candidate_vaddcmul_20" i.val at rf
    exact lf.trans ((v184 i).trans rf.symm)
  have v185 : ∀ i : Fin 512, (left.states 186).mem "vsqrt_20" i.val=(right.states 181).mem "candidate_vsqrt_20" i.val := by
    intro i
    exact pair185_same_run M (left.states 185) (right.states 180) (left.states 186) (right.states 181)
      (left.step (185 : Fin 290)) (right.step (180 : Fin 290)) d185_0 i
  have d186_0 : ∀ i : Fin 512, (left.states 186).mem "vsqrt_20" i.val=(right.states 212).mem "candidate_vsqrt_20" i.val := by
    intro i
    have lf := original_read M initial left (185 : Fin 290) 186 i.val (by decide) (by decide)
    change (left.states 186).mem "vsqrt_20" i.val=(left.states 186).mem "vsqrt_20" i.val at lf
    have rf := candidate_read M initial right (180 : Fin 290) 212 i.val (by decide) (by decide)
    change (right.states 212).mem "candidate_vsqrt_20" i.val=(right.states 181).mem "candidate_vsqrt_20" i.val at rf
    exact lf.trans ((v185 i).trans rf.symm)
  have v186 : ∀ i : Fin 512, (left.states 187).mem "vdiv_20" i.val=(right.states 213).mem "candidate_vdiv_20" i.val := by
    intro i
    exact pair186_same_run M (left.states 186) (right.states 212) (left.states 187) (right.states 213)
      (left.step (186 : Fin 290)) (right.step (212 : Fin 290)) d186_0 i
  have d187_0 : ∀ i : Fin 512, (left.states 187).mem "vdiv_20" i.val=(right.states 244).mem "candidate_vdiv_20" i.val := by
    intro i
    have lf := original_read M initial left (186 : Fin 290) 187 i.val (by decide) (by decide)
    change (left.states 187).mem "vdiv_20" i.val=(left.states 187).mem "vdiv_20" i.val at lf
    have rf := candidate_read M initial right (212 : Fin 290) 244 i.val (by decide) (by decide)
    change (right.states 244).mem "candidate_vdiv_20" i.val=(right.states 213).mem "candidate_vdiv_20" i.val at rf
    exact lf.trans ((v186 i).trans rf.symm)
  have v187 : ∀ i : Fin 512, (left.states 188).mem "vadd_20" i.val=(right.states 245).mem "candidate_vadd_20" i.val := by
    intro i
    exact pair187_same_run M (left.states 187) (right.states 244) (left.states 188) (right.states 245)
      (left.step (187 : Fin 290)) (right.step (244 : Fin 290)) d187_0 i
  have d188_0 : ∀ i : Fin 512, (left.states 188).mem "vmul_40" i.val=(right.states 276).mem "candidate_vmul_20" i.val := by
    intro i
    have lf := original_read M initial left (181 : Fin 290) 188 i.val (by decide) (by decide)
    change (left.states 188).mem "vmul_40" i.val=(left.states 182).mem "vmul_40" i.val at lf
    have rf := candidate_read M initial right (52 : Fin 290) 276 i.val (by decide) (by decide)
    change (right.states 276).mem "candidate_vmul_20" i.val=(right.states 53).mem "candidate_vmul_20" i.val at rf
    exact lf.trans ((v181 i).trans rf.symm)
  have d188_1 : ∀ i : Fin 512, (left.states 188).mem "vlerp_20" i.val=(right.states 276).mem "candidate_vlerp_20" i.val := by
    intro i
    have lf := original_read M initial left (182 : Fin 290) 188 i.val (by decide) (by decide)
    change (left.states 188).mem "vlerp_20" i.val=(left.states 183).mem "vlerp_20" i.val at lf
    have rf := candidate_read M initial right (84 : Fin 290) 276 i.val (by decide) (by decide)
    change (right.states 276).mem "candidate_vlerp_20" i.val=(right.states 85).mem "candidate_vlerp_20" i.val at rf
    exact lf.trans ((v182 i).trans rf.symm)
  have d188_2 : ∀ i : Fin 512, (left.states 188).mem "vadd_20" i.val=(right.states 276).mem "candidate_vadd_20" i.val := by
    intro i
    have lf := original_read M initial left (187 : Fin 290) 188 i.val (by decide) (by decide)
    change (left.states 188).mem "vadd_20" i.val=(left.states 188).mem "vadd_20" i.val at lf
    have rf := candidate_read M initial right (244 : Fin 290) 276 i.val (by decide) (by decide)
    change (right.states 276).mem "candidate_vadd_20" i.val=(right.states 245).mem "candidate_vadd_20" i.val at rf
    exact lf.trans ((v187 i).trans rf.symm)
  have v188 : ∀ i : Fin 512, (left.states 189).mem "vaddcdiv_20" i.val=(right.states 277).mem "candidate_vaddcdiv_20" i.val := by
    intro i
    exact pair188_same_run M (left.states 188) (right.states 276) (left.states 189) (right.states 277)
      (left.step (188 : Fin 290)) (right.step (276 : Fin 290)) d188_0 d188_1 d188_2 i
  have d189_0 : ∀ i : Fin 16384, (left.states 189).mem "input0" i.val=(right.states 21).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 189 i.val (by decide),
      candidate_input0_before M initial right 21 i.val (by decide)]
  have v189 : ∀ i : Fin 512, (left.states 190).mem "vto_copy_21" i.val=(right.states 22).mem "candidate_vto_copy_21" i.val := by
    intro i
    exact pair189_same_run M (left.states 189) (right.states 21) (left.states 190) (right.states 22)
      (left.step (189 : Fin 290)) (right.step (21 : Fin 290)) d189_0 i
  have d190_0 : ∀ i : Fin 16384, (left.states 190).mem "parameter0" i.val=(right.states 53).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 190 i.val (by decide),
      candidate_parameter0_before M initial right 53 i.val (by decide)]
  have v190 : ∀ i : Fin 512, (left.states 191).mem "vmul_42" i.val=(right.states 54).mem "candidate_vmul_21" i.val := by
    intro i
    exact pair190_same_run M (left.states 190) (right.states 53) (left.states 191) (right.states 54)
      (left.step (190 : Fin 290)) (right.step (53 : Fin 290)) d190_0 i
  have d191_0 : ∀ i : Fin 512, (left.states 191).mem "vto_copy_21" i.val=(right.states 85).mem "candidate_vto_copy_21" i.val := by
    intro i
    have lf := original_read M initial left (189 : Fin 290) 191 i.val (by decide) (by decide)
    change (left.states 191).mem "vto_copy_21" i.val=(left.states 190).mem "vto_copy_21" i.val at lf
    have rf := candidate_read M initial right (21 : Fin 290) 85 i.val (by decide) (by decide)
    change (right.states 85).mem "candidate_vto_copy_21" i.val=(right.states 22).mem "candidate_vto_copy_21" i.val at rf
    exact lf.trans ((v189 i).trans rf.symm)
  have v191 : ∀ i : Fin 512, (left.states 192).mem "vlerp_21" i.val=(right.states 86).mem "candidate_vlerp_21" i.val := by
    intro i
    exact pair191_same_run M (left.states 191) (right.states 85) (left.states 192) (right.states 86)
      (left.step (191 : Fin 290)) (right.step (85 : Fin 290)) d191_0 i
  have v192 : ∀ i : Fin 512, (left.states 193).mem "vmul_43" i.val=(right.states 118).mem "candidate_vmul_53" i.val := by
    intro i
    exact pair192_same_run M (left.states 192) (right.states 117) (left.states 193) (right.states 118)
      (left.step (192 : Fin 290)) (right.step (117 : Fin 290))  i
  have d193_0 : ∀ i : Fin 512, (left.states 193).mem "vmul_43" i.val=(right.states 149).mem "candidate_vmul_53" i.val := by
    intro i
    have lf := original_read M initial left (192 : Fin 290) 193 i.val (by decide) (by decide)
    change (left.states 193).mem "vmul_43" i.val=(left.states 193).mem "vmul_43" i.val at lf
    have rf := candidate_read M initial right (117 : Fin 290) 149 i.val (by decide) (by decide)
    change (right.states 149).mem "candidate_vmul_53" i.val=(right.states 118).mem "candidate_vmul_53" i.val at rf
    exact lf.trans ((v192 i).trans rf.symm)
  have d193_1 : ∀ i : Fin 512, (left.states 193).mem "vto_copy_21" i.val=(right.states 149).mem "candidate_vto_copy_21" i.val := by
    intro i
    have lf := original_read M initial left (189 : Fin 290) 193 i.val (by decide) (by decide)
    change (left.states 193).mem "vto_copy_21" i.val=(left.states 190).mem "vto_copy_21" i.val at lf
    have rf := candidate_read M initial right (21 : Fin 290) 149 i.val (by decide) (by decide)
    change (right.states 149).mem "candidate_vto_copy_21" i.val=(right.states 22).mem "candidate_vto_copy_21" i.val at rf
    exact lf.trans ((v189 i).trans rf.symm)
  have v193 : ∀ i : Fin 512, (left.states 194).mem "vaddcmul_21" i.val=(right.states 150).mem "candidate_vaddcmul_21" i.val := by
    intro i
    exact pair193_same_run M (left.states 193) (right.states 149) (left.states 194) (right.states 150)
      (left.step (193 : Fin 290)) (right.step (149 : Fin 290)) d193_0 d193_1 i
  have d194_0 : ∀ i : Fin 512, (left.states 194).mem "vaddcmul_21" i.val=(right.states 181).mem "candidate_vaddcmul_21" i.val := by
    intro i
    have lf := original_read M initial left (193 : Fin 290) 194 i.val (by decide) (by decide)
    change (left.states 194).mem "vaddcmul_21" i.val=(left.states 194).mem "vaddcmul_21" i.val at lf
    have rf := candidate_read M initial right (149 : Fin 290) 181 i.val (by decide) (by decide)
    change (right.states 181).mem "candidate_vaddcmul_21" i.val=(right.states 150).mem "candidate_vaddcmul_21" i.val at rf
    exact lf.trans ((v193 i).trans rf.symm)
  have v194 : ∀ i : Fin 512, (left.states 195).mem "vsqrt_21" i.val=(right.states 182).mem "candidate_vsqrt_21" i.val := by
    intro i
    exact pair194_same_run M (left.states 194) (right.states 181) (left.states 195) (right.states 182)
      (left.step (194 : Fin 290)) (right.step (181 : Fin 290)) d194_0 i
  have d195_0 : ∀ i : Fin 512, (left.states 195).mem "vsqrt_21" i.val=(right.states 213).mem "candidate_vsqrt_21" i.val := by
    intro i
    have lf := original_read M initial left (194 : Fin 290) 195 i.val (by decide) (by decide)
    change (left.states 195).mem "vsqrt_21" i.val=(left.states 195).mem "vsqrt_21" i.val at lf
    have rf := candidate_read M initial right (181 : Fin 290) 213 i.val (by decide) (by decide)
    change (right.states 213).mem "candidate_vsqrt_21" i.val=(right.states 182).mem "candidate_vsqrt_21" i.val at rf
    exact lf.trans ((v194 i).trans rf.symm)
  have v195 : ∀ i : Fin 512, (left.states 196).mem "vdiv_21" i.val=(right.states 214).mem "candidate_vdiv_21" i.val := by
    intro i
    exact pair195_same_run M (left.states 195) (right.states 213) (left.states 196) (right.states 214)
      (left.step (195 : Fin 290)) (right.step (213 : Fin 290)) d195_0 i
  have d196_0 : ∀ i : Fin 512, (left.states 196).mem "vdiv_21" i.val=(right.states 245).mem "candidate_vdiv_21" i.val := by
    intro i
    have lf := original_read M initial left (195 : Fin 290) 196 i.val (by decide) (by decide)
    change (left.states 196).mem "vdiv_21" i.val=(left.states 196).mem "vdiv_21" i.val at lf
    have rf := candidate_read M initial right (213 : Fin 290) 245 i.val (by decide) (by decide)
    change (right.states 245).mem "candidate_vdiv_21" i.val=(right.states 214).mem "candidate_vdiv_21" i.val at rf
    exact lf.trans ((v195 i).trans rf.symm)
  have v196 : ∀ i : Fin 512, (left.states 197).mem "vadd_21" i.val=(right.states 246).mem "candidate_vadd_21" i.val := by
    intro i
    exact pair196_same_run M (left.states 196) (right.states 245) (left.states 197) (right.states 246)
      (left.step (196 : Fin 290)) (right.step (245 : Fin 290)) d196_0 i
  have d197_0 : ∀ i : Fin 512, (left.states 197).mem "vmul_42" i.val=(right.states 277).mem "candidate_vmul_21" i.val := by
    intro i
    have lf := original_read M initial left (190 : Fin 290) 197 i.val (by decide) (by decide)
    change (left.states 197).mem "vmul_42" i.val=(left.states 191).mem "vmul_42" i.val at lf
    have rf := candidate_read M initial right (53 : Fin 290) 277 i.val (by decide) (by decide)
    change (right.states 277).mem "candidate_vmul_21" i.val=(right.states 54).mem "candidate_vmul_21" i.val at rf
    exact lf.trans ((v190 i).trans rf.symm)
  have d197_1 : ∀ i : Fin 512, (left.states 197).mem "vlerp_21" i.val=(right.states 277).mem "candidate_vlerp_21" i.val := by
    intro i
    have lf := original_read M initial left (191 : Fin 290) 197 i.val (by decide) (by decide)
    change (left.states 197).mem "vlerp_21" i.val=(left.states 192).mem "vlerp_21" i.val at lf
    have rf := candidate_read M initial right (85 : Fin 290) 277 i.val (by decide) (by decide)
    change (right.states 277).mem "candidate_vlerp_21" i.val=(right.states 86).mem "candidate_vlerp_21" i.val at rf
    exact lf.trans ((v191 i).trans rf.symm)
  have d197_2 : ∀ i : Fin 512, (left.states 197).mem "vadd_21" i.val=(right.states 277).mem "candidate_vadd_21" i.val := by
    intro i
    have lf := original_read M initial left (196 : Fin 290) 197 i.val (by decide) (by decide)
    change (left.states 197).mem "vadd_21" i.val=(left.states 197).mem "vadd_21" i.val at lf
    have rf := candidate_read M initial right (245 : Fin 290) 277 i.val (by decide) (by decide)
    change (right.states 277).mem "candidate_vadd_21" i.val=(right.states 246).mem "candidate_vadd_21" i.val at rf
    exact lf.trans ((v196 i).trans rf.symm)
  have v197 : ∀ i : Fin 512, (left.states 198).mem "vaddcdiv_21" i.val=(right.states 278).mem "candidate_vaddcdiv_21" i.val := by
    intro i
    exact pair197_same_run M (left.states 197) (right.states 277) (left.states 198) (right.states 278)
      (left.step (197 : Fin 290)) (right.step (277 : Fin 290)) d197_0 d197_1 d197_2 i
  have d198_0 : ∀ i : Fin 16384, (left.states 198).mem "input0" i.val=(right.states 22).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 198 i.val (by decide),
      candidate_input0_before M initial right 22 i.val (by decide)]
  have v198 : ∀ i : Fin 512, (left.states 199).mem "vto_copy_22" i.val=(right.states 23).mem "candidate_vto_copy_22" i.val := by
    intro i
    exact pair198_same_run M (left.states 198) (right.states 22) (left.states 199) (right.states 23)
      (left.step (198 : Fin 290)) (right.step (22 : Fin 290)) d198_0 i
  have d199_0 : ∀ i : Fin 16384, (left.states 199).mem "parameter0" i.val=(right.states 54).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 199 i.val (by decide),
      candidate_parameter0_before M initial right 54 i.val (by decide)]
  have v199 : ∀ i : Fin 512, (left.states 200).mem "vmul_44" i.val=(right.states 55).mem "candidate_vmul_22" i.val := by
    intro i
    exact pair199_same_run M (left.states 199) (right.states 54) (left.states 200) (right.states 55)
      (left.step (199 : Fin 290)) (right.step (54 : Fin 290)) d199_0 i
  have d200_0 : ∀ i : Fin 512, (left.states 200).mem "vto_copy_22" i.val=(right.states 86).mem "candidate_vto_copy_22" i.val := by
    intro i
    have lf := original_read M initial left (198 : Fin 290) 200 i.val (by decide) (by decide)
    change (left.states 200).mem "vto_copy_22" i.val=(left.states 199).mem "vto_copy_22" i.val at lf
    have rf := candidate_read M initial right (22 : Fin 290) 86 i.val (by decide) (by decide)
    change (right.states 86).mem "candidate_vto_copy_22" i.val=(right.states 23).mem "candidate_vto_copy_22" i.val at rf
    exact lf.trans ((v198 i).trans rf.symm)
  have v200 : ∀ i : Fin 512, (left.states 201).mem "vlerp_22" i.val=(right.states 87).mem "candidate_vlerp_22" i.val := by
    intro i
    exact pair200_same_run M (left.states 200) (right.states 86) (left.states 201) (right.states 87)
      (left.step (200 : Fin 290)) (right.step (86 : Fin 290)) d200_0 i
  have v201 : ∀ i : Fin 512, (left.states 202).mem "vmul_45" i.val=(right.states 119).mem "candidate_vmul_54" i.val := by
    intro i
    exact pair201_same_run M (left.states 201) (right.states 118) (left.states 202) (right.states 119)
      (left.step (201 : Fin 290)) (right.step (118 : Fin 290))  i
  have d202_0 : ∀ i : Fin 512, (left.states 202).mem "vmul_45" i.val=(right.states 150).mem "candidate_vmul_54" i.val := by
    intro i
    have lf := original_read M initial left (201 : Fin 290) 202 i.val (by decide) (by decide)
    change (left.states 202).mem "vmul_45" i.val=(left.states 202).mem "vmul_45" i.val at lf
    have rf := candidate_read M initial right (118 : Fin 290) 150 i.val (by decide) (by decide)
    change (right.states 150).mem "candidate_vmul_54" i.val=(right.states 119).mem "candidate_vmul_54" i.val at rf
    exact lf.trans ((v201 i).trans rf.symm)
  have d202_1 : ∀ i : Fin 512, (left.states 202).mem "vto_copy_22" i.val=(right.states 150).mem "candidate_vto_copy_22" i.val := by
    intro i
    have lf := original_read M initial left (198 : Fin 290) 202 i.val (by decide) (by decide)
    change (left.states 202).mem "vto_copy_22" i.val=(left.states 199).mem "vto_copy_22" i.val at lf
    have rf := candidate_read M initial right (22 : Fin 290) 150 i.val (by decide) (by decide)
    change (right.states 150).mem "candidate_vto_copy_22" i.val=(right.states 23).mem "candidate_vto_copy_22" i.val at rf
    exact lf.trans ((v198 i).trans rf.symm)
  have v202 : ∀ i : Fin 512, (left.states 203).mem "vaddcmul_22" i.val=(right.states 151).mem "candidate_vaddcmul_22" i.val := by
    intro i
    exact pair202_same_run M (left.states 202) (right.states 150) (left.states 203) (right.states 151)
      (left.step (202 : Fin 290)) (right.step (150 : Fin 290)) d202_0 d202_1 i
  have d203_0 : ∀ i : Fin 512, (left.states 203).mem "vaddcmul_22" i.val=(right.states 182).mem "candidate_vaddcmul_22" i.val := by
    intro i
    have lf := original_read M initial left (202 : Fin 290) 203 i.val (by decide) (by decide)
    change (left.states 203).mem "vaddcmul_22" i.val=(left.states 203).mem "vaddcmul_22" i.val at lf
    have rf := candidate_read M initial right (150 : Fin 290) 182 i.val (by decide) (by decide)
    change (right.states 182).mem "candidate_vaddcmul_22" i.val=(right.states 151).mem "candidate_vaddcmul_22" i.val at rf
    exact lf.trans ((v202 i).trans rf.symm)
  have v203 : ∀ i : Fin 512, (left.states 204).mem "vsqrt_22" i.val=(right.states 183).mem "candidate_vsqrt_22" i.val := by
    intro i
    exact pair203_same_run M (left.states 203) (right.states 182) (left.states 204) (right.states 183)
      (left.step (203 : Fin 290)) (right.step (182 : Fin 290)) d203_0 i
  have d204_0 : ∀ i : Fin 512, (left.states 204).mem "vsqrt_22" i.val=(right.states 214).mem "candidate_vsqrt_22" i.val := by
    intro i
    have lf := original_read M initial left (203 : Fin 290) 204 i.val (by decide) (by decide)
    change (left.states 204).mem "vsqrt_22" i.val=(left.states 204).mem "vsqrt_22" i.val at lf
    have rf := candidate_read M initial right (182 : Fin 290) 214 i.val (by decide) (by decide)
    change (right.states 214).mem "candidate_vsqrt_22" i.val=(right.states 183).mem "candidate_vsqrt_22" i.val at rf
    exact lf.trans ((v203 i).trans rf.symm)
  have v204 : ∀ i : Fin 512, (left.states 205).mem "vdiv_22" i.val=(right.states 215).mem "candidate_vdiv_22" i.val := by
    intro i
    exact pair204_same_run M (left.states 204) (right.states 214) (left.states 205) (right.states 215)
      (left.step (204 : Fin 290)) (right.step (214 : Fin 290)) d204_0 i
  have d205_0 : ∀ i : Fin 512, (left.states 205).mem "vdiv_22" i.val=(right.states 246).mem "candidate_vdiv_22" i.val := by
    intro i
    have lf := original_read M initial left (204 : Fin 290) 205 i.val (by decide) (by decide)
    change (left.states 205).mem "vdiv_22" i.val=(left.states 205).mem "vdiv_22" i.val at lf
    have rf := candidate_read M initial right (214 : Fin 290) 246 i.val (by decide) (by decide)
    change (right.states 246).mem "candidate_vdiv_22" i.val=(right.states 215).mem "candidate_vdiv_22" i.val at rf
    exact lf.trans ((v204 i).trans rf.symm)
  have v205 : ∀ i : Fin 512, (left.states 206).mem "vadd_22" i.val=(right.states 247).mem "candidate_vadd_22" i.val := by
    intro i
    exact pair205_same_run M (left.states 205) (right.states 246) (left.states 206) (right.states 247)
      (left.step (205 : Fin 290)) (right.step (246 : Fin 290)) d205_0 i
  have d206_0 : ∀ i : Fin 512, (left.states 206).mem "vmul_44" i.val=(right.states 278).mem "candidate_vmul_22" i.val := by
    intro i
    have lf := original_read M initial left (199 : Fin 290) 206 i.val (by decide) (by decide)
    change (left.states 206).mem "vmul_44" i.val=(left.states 200).mem "vmul_44" i.val at lf
    have rf := candidate_read M initial right (54 : Fin 290) 278 i.val (by decide) (by decide)
    change (right.states 278).mem "candidate_vmul_22" i.val=(right.states 55).mem "candidate_vmul_22" i.val at rf
    exact lf.trans ((v199 i).trans rf.symm)
  have d206_1 : ∀ i : Fin 512, (left.states 206).mem "vlerp_22" i.val=(right.states 278).mem "candidate_vlerp_22" i.val := by
    intro i
    have lf := original_read M initial left (200 : Fin 290) 206 i.val (by decide) (by decide)
    change (left.states 206).mem "vlerp_22" i.val=(left.states 201).mem "vlerp_22" i.val at lf
    have rf := candidate_read M initial right (86 : Fin 290) 278 i.val (by decide) (by decide)
    change (right.states 278).mem "candidate_vlerp_22" i.val=(right.states 87).mem "candidate_vlerp_22" i.val at rf
    exact lf.trans ((v200 i).trans rf.symm)
  have d206_2 : ∀ i : Fin 512, (left.states 206).mem "vadd_22" i.val=(right.states 278).mem "candidate_vadd_22" i.val := by
    intro i
    have lf := original_read M initial left (205 : Fin 290) 206 i.val (by decide) (by decide)
    change (left.states 206).mem "vadd_22" i.val=(left.states 206).mem "vadd_22" i.val at lf
    have rf := candidate_read M initial right (246 : Fin 290) 278 i.val (by decide) (by decide)
    change (right.states 278).mem "candidate_vadd_22" i.val=(right.states 247).mem "candidate_vadd_22" i.val at rf
    exact lf.trans ((v205 i).trans rf.symm)
  have v206 : ∀ i : Fin 512, (left.states 207).mem "vaddcdiv_22" i.val=(right.states 279).mem "candidate_vaddcdiv_22" i.val := by
    intro i
    exact pair206_same_run M (left.states 206) (right.states 278) (left.states 207) (right.states 279)
      (left.step (206 : Fin 290)) (right.step (278 : Fin 290)) d206_0 d206_1 d206_2 i
  have d207_0 : ∀ i : Fin 16384, (left.states 207).mem "input0" i.val=(right.states 23).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 207 i.val (by decide),
      candidate_input0_before M initial right 23 i.val (by decide)]
  have v207 : ∀ i : Fin 512, (left.states 208).mem "vto_copy_23" i.val=(right.states 24).mem "candidate_vto_copy_23" i.val := by
    intro i
    exact pair207_same_run M (left.states 207) (right.states 23) (left.states 208) (right.states 24)
      (left.step (207 : Fin 290)) (right.step (23 : Fin 290)) d207_0 i
  have d208_0 : ∀ i : Fin 16384, (left.states 208).mem "parameter0" i.val=(right.states 55).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 208 i.val (by decide),
      candidate_parameter0_before M initial right 55 i.val (by decide)]
  have v208 : ∀ i : Fin 512, (left.states 209).mem "vmul_46" i.val=(right.states 56).mem "candidate_vmul_23" i.val := by
    intro i
    exact pair208_same_run M (left.states 208) (right.states 55) (left.states 209) (right.states 56)
      (left.step (208 : Fin 290)) (right.step (55 : Fin 290)) d208_0 i
  have d209_0 : ∀ i : Fin 512, (left.states 209).mem "vto_copy_23" i.val=(right.states 87).mem "candidate_vto_copy_23" i.val := by
    intro i
    have lf := original_read M initial left (207 : Fin 290) 209 i.val (by decide) (by decide)
    change (left.states 209).mem "vto_copy_23" i.val=(left.states 208).mem "vto_copy_23" i.val at lf
    have rf := candidate_read M initial right (23 : Fin 290) 87 i.val (by decide) (by decide)
    change (right.states 87).mem "candidate_vto_copy_23" i.val=(right.states 24).mem "candidate_vto_copy_23" i.val at rf
    exact lf.trans ((v207 i).trans rf.symm)
  have v209 : ∀ i : Fin 512, (left.states 210).mem "vlerp_23" i.val=(right.states 88).mem "candidate_vlerp_23" i.val := by
    intro i
    exact pair209_same_run M (left.states 209) (right.states 87) (left.states 210) (right.states 88)
      (left.step (209 : Fin 290)) (right.step (87 : Fin 290)) d209_0 i
  have v210 : ∀ i : Fin 512, (left.states 211).mem "vmul_47" i.val=(right.states 120).mem "candidate_vmul_55" i.val := by
    intro i
    exact pair210_same_run M (left.states 210) (right.states 119) (left.states 211) (right.states 120)
      (left.step (210 : Fin 290)) (right.step (119 : Fin 290))  i
  have d211_0 : ∀ i : Fin 512, (left.states 211).mem "vmul_47" i.val=(right.states 151).mem "candidate_vmul_55" i.val := by
    intro i
    have lf := original_read M initial left (210 : Fin 290) 211 i.val (by decide) (by decide)
    change (left.states 211).mem "vmul_47" i.val=(left.states 211).mem "vmul_47" i.val at lf
    have rf := candidate_read M initial right (119 : Fin 290) 151 i.val (by decide) (by decide)
    change (right.states 151).mem "candidate_vmul_55" i.val=(right.states 120).mem "candidate_vmul_55" i.val at rf
    exact lf.trans ((v210 i).trans rf.symm)
  have d211_1 : ∀ i : Fin 512, (left.states 211).mem "vto_copy_23" i.val=(right.states 151).mem "candidate_vto_copy_23" i.val := by
    intro i
    have lf := original_read M initial left (207 : Fin 290) 211 i.val (by decide) (by decide)
    change (left.states 211).mem "vto_copy_23" i.val=(left.states 208).mem "vto_copy_23" i.val at lf
    have rf := candidate_read M initial right (23 : Fin 290) 151 i.val (by decide) (by decide)
    change (right.states 151).mem "candidate_vto_copy_23" i.val=(right.states 24).mem "candidate_vto_copy_23" i.val at rf
    exact lf.trans ((v207 i).trans rf.symm)
  have v211 : ∀ i : Fin 512, (left.states 212).mem "vaddcmul_23" i.val=(right.states 152).mem "candidate_vaddcmul_23" i.val := by
    intro i
    exact pair211_same_run M (left.states 211) (right.states 151) (left.states 212) (right.states 152)
      (left.step (211 : Fin 290)) (right.step (151 : Fin 290)) d211_0 d211_1 i
  have d212_0 : ∀ i : Fin 512, (left.states 212).mem "vaddcmul_23" i.val=(right.states 183).mem "candidate_vaddcmul_23" i.val := by
    intro i
    have lf := original_read M initial left (211 : Fin 290) 212 i.val (by decide) (by decide)
    change (left.states 212).mem "vaddcmul_23" i.val=(left.states 212).mem "vaddcmul_23" i.val at lf
    have rf := candidate_read M initial right (151 : Fin 290) 183 i.val (by decide) (by decide)
    change (right.states 183).mem "candidate_vaddcmul_23" i.val=(right.states 152).mem "candidate_vaddcmul_23" i.val at rf
    exact lf.trans ((v211 i).trans rf.symm)
  have v212 : ∀ i : Fin 512, (left.states 213).mem "vsqrt_23" i.val=(right.states 184).mem "candidate_vsqrt_23" i.val := by
    intro i
    exact pair212_same_run M (left.states 212) (right.states 183) (left.states 213) (right.states 184)
      (left.step (212 : Fin 290)) (right.step (183 : Fin 290)) d212_0 i
  have d213_0 : ∀ i : Fin 512, (left.states 213).mem "vsqrt_23" i.val=(right.states 215).mem "candidate_vsqrt_23" i.val := by
    intro i
    have lf := original_read M initial left (212 : Fin 290) 213 i.val (by decide) (by decide)
    change (left.states 213).mem "vsqrt_23" i.val=(left.states 213).mem "vsqrt_23" i.val at lf
    have rf := candidate_read M initial right (183 : Fin 290) 215 i.val (by decide) (by decide)
    change (right.states 215).mem "candidate_vsqrt_23" i.val=(right.states 184).mem "candidate_vsqrt_23" i.val at rf
    exact lf.trans ((v212 i).trans rf.symm)
  have v213 : ∀ i : Fin 512, (left.states 214).mem "vdiv_23" i.val=(right.states 216).mem "candidate_vdiv_23" i.val := by
    intro i
    exact pair213_same_run M (left.states 213) (right.states 215) (left.states 214) (right.states 216)
      (left.step (213 : Fin 290)) (right.step (215 : Fin 290)) d213_0 i
  have d214_0 : ∀ i : Fin 512, (left.states 214).mem "vdiv_23" i.val=(right.states 247).mem "candidate_vdiv_23" i.val := by
    intro i
    have lf := original_read M initial left (213 : Fin 290) 214 i.val (by decide) (by decide)
    change (left.states 214).mem "vdiv_23" i.val=(left.states 214).mem "vdiv_23" i.val at lf
    have rf := candidate_read M initial right (215 : Fin 290) 247 i.val (by decide) (by decide)
    change (right.states 247).mem "candidate_vdiv_23" i.val=(right.states 216).mem "candidate_vdiv_23" i.val at rf
    exact lf.trans ((v213 i).trans rf.symm)
  have v214 : ∀ i : Fin 512, (left.states 215).mem "vadd_23" i.val=(right.states 248).mem "candidate_vadd_23" i.val := by
    intro i
    exact pair214_same_run M (left.states 214) (right.states 247) (left.states 215) (right.states 248)
      (left.step (214 : Fin 290)) (right.step (247 : Fin 290)) d214_0 i
  have d215_0 : ∀ i : Fin 512, (left.states 215).mem "vmul_46" i.val=(right.states 279).mem "candidate_vmul_23" i.val := by
    intro i
    have lf := original_read M initial left (208 : Fin 290) 215 i.val (by decide) (by decide)
    change (left.states 215).mem "vmul_46" i.val=(left.states 209).mem "vmul_46" i.val at lf
    have rf := candidate_read M initial right (55 : Fin 290) 279 i.val (by decide) (by decide)
    change (right.states 279).mem "candidate_vmul_23" i.val=(right.states 56).mem "candidate_vmul_23" i.val at rf
    exact lf.trans ((v208 i).trans rf.symm)
  have d215_1 : ∀ i : Fin 512, (left.states 215).mem "vlerp_23" i.val=(right.states 279).mem "candidate_vlerp_23" i.val := by
    intro i
    have lf := original_read M initial left (209 : Fin 290) 215 i.val (by decide) (by decide)
    change (left.states 215).mem "vlerp_23" i.val=(left.states 210).mem "vlerp_23" i.val at lf
    have rf := candidate_read M initial right (87 : Fin 290) 279 i.val (by decide) (by decide)
    change (right.states 279).mem "candidate_vlerp_23" i.val=(right.states 88).mem "candidate_vlerp_23" i.val at rf
    exact lf.trans ((v209 i).trans rf.symm)
  have d215_2 : ∀ i : Fin 512, (left.states 215).mem "vadd_23" i.val=(right.states 279).mem "candidate_vadd_23" i.val := by
    intro i
    have lf := original_read M initial left (214 : Fin 290) 215 i.val (by decide) (by decide)
    change (left.states 215).mem "vadd_23" i.val=(left.states 215).mem "vadd_23" i.val at lf
    have rf := candidate_read M initial right (247 : Fin 290) 279 i.val (by decide) (by decide)
    change (right.states 279).mem "candidate_vadd_23" i.val=(right.states 248).mem "candidate_vadd_23" i.val at rf
    exact lf.trans ((v214 i).trans rf.symm)
  have v215 : ∀ i : Fin 512, (left.states 216).mem "vaddcdiv_23" i.val=(right.states 280).mem "candidate_vaddcdiv_23" i.val := by
    intro i
    exact pair215_same_run M (left.states 215) (right.states 279) (left.states 216) (right.states 280)
      (left.step (215 : Fin 290)) (right.step (279 : Fin 290)) d215_0 d215_1 d215_2 i
  have d216_0 : ∀ i : Fin 16384, (left.states 216).mem "input0" i.val=(right.states 24).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 216 i.val (by decide),
      candidate_input0_before M initial right 24 i.val (by decide)]
  have v216 : ∀ i : Fin 512, (left.states 217).mem "vto_copy_24" i.val=(right.states 25).mem "candidate_vto_copy_24" i.val := by
    intro i
    exact pair216_same_run M (left.states 216) (right.states 24) (left.states 217) (right.states 25)
      (left.step (216 : Fin 290)) (right.step (24 : Fin 290)) d216_0 i
  have d217_0 : ∀ i : Fin 16384, (left.states 217).mem "parameter0" i.val=(right.states 56).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 217 i.val (by decide),
      candidate_parameter0_before M initial right 56 i.val (by decide)]
  have v217 : ∀ i : Fin 512, (left.states 218).mem "vmul_48" i.val=(right.states 57).mem "candidate_vmul_24" i.val := by
    intro i
    exact pair217_same_run M (left.states 217) (right.states 56) (left.states 218) (right.states 57)
      (left.step (217 : Fin 290)) (right.step (56 : Fin 290)) d217_0 i
  have d218_0 : ∀ i : Fin 512, (left.states 218).mem "vto_copy_24" i.val=(right.states 88).mem "candidate_vto_copy_24" i.val := by
    intro i
    have lf := original_read M initial left (216 : Fin 290) 218 i.val (by decide) (by decide)
    change (left.states 218).mem "vto_copy_24" i.val=(left.states 217).mem "vto_copy_24" i.val at lf
    have rf := candidate_read M initial right (24 : Fin 290) 88 i.val (by decide) (by decide)
    change (right.states 88).mem "candidate_vto_copy_24" i.val=(right.states 25).mem "candidate_vto_copy_24" i.val at rf
    exact lf.trans ((v216 i).trans rf.symm)
  have v218 : ∀ i : Fin 512, (left.states 219).mem "vlerp_24" i.val=(right.states 89).mem "candidate_vlerp_24" i.val := by
    intro i
    exact pair218_same_run M (left.states 218) (right.states 88) (left.states 219) (right.states 89)
      (left.step (218 : Fin 290)) (right.step (88 : Fin 290)) d218_0 i
  have v219 : ∀ i : Fin 512, (left.states 220).mem "vmul_49" i.val=(right.states 121).mem "candidate_vmul_56" i.val := by
    intro i
    exact pair219_same_run M (left.states 219) (right.states 120) (left.states 220) (right.states 121)
      (left.step (219 : Fin 290)) (right.step (120 : Fin 290))  i
  have d220_0 : ∀ i : Fin 512, (left.states 220).mem "vmul_49" i.val=(right.states 152).mem "candidate_vmul_56" i.val := by
    intro i
    have lf := original_read M initial left (219 : Fin 290) 220 i.val (by decide) (by decide)
    change (left.states 220).mem "vmul_49" i.val=(left.states 220).mem "vmul_49" i.val at lf
    have rf := candidate_read M initial right (120 : Fin 290) 152 i.val (by decide) (by decide)
    change (right.states 152).mem "candidate_vmul_56" i.val=(right.states 121).mem "candidate_vmul_56" i.val at rf
    exact lf.trans ((v219 i).trans rf.symm)
  have d220_1 : ∀ i : Fin 512, (left.states 220).mem "vto_copy_24" i.val=(right.states 152).mem "candidate_vto_copy_24" i.val := by
    intro i
    have lf := original_read M initial left (216 : Fin 290) 220 i.val (by decide) (by decide)
    change (left.states 220).mem "vto_copy_24" i.val=(left.states 217).mem "vto_copy_24" i.val at lf
    have rf := candidate_read M initial right (24 : Fin 290) 152 i.val (by decide) (by decide)
    change (right.states 152).mem "candidate_vto_copy_24" i.val=(right.states 25).mem "candidate_vto_copy_24" i.val at rf
    exact lf.trans ((v216 i).trans rf.symm)
  have v220 : ∀ i : Fin 512, (left.states 221).mem "vaddcmul_24" i.val=(right.states 153).mem "candidate_vaddcmul_24" i.val := by
    intro i
    exact pair220_same_run M (left.states 220) (right.states 152) (left.states 221) (right.states 153)
      (left.step (220 : Fin 290)) (right.step (152 : Fin 290)) d220_0 d220_1 i
  have d221_0 : ∀ i : Fin 512, (left.states 221).mem "vaddcmul_24" i.val=(right.states 184).mem "candidate_vaddcmul_24" i.val := by
    intro i
    have lf := original_read M initial left (220 : Fin 290) 221 i.val (by decide) (by decide)
    change (left.states 221).mem "vaddcmul_24" i.val=(left.states 221).mem "vaddcmul_24" i.val at lf
    have rf := candidate_read M initial right (152 : Fin 290) 184 i.val (by decide) (by decide)
    change (right.states 184).mem "candidate_vaddcmul_24" i.val=(right.states 153).mem "candidate_vaddcmul_24" i.val at rf
    exact lf.trans ((v220 i).trans rf.symm)
  have v221 : ∀ i : Fin 512, (left.states 222).mem "vsqrt_24" i.val=(right.states 185).mem "candidate_vsqrt_24" i.val := by
    intro i
    exact pair221_same_run M (left.states 221) (right.states 184) (left.states 222) (right.states 185)
      (left.step (221 : Fin 290)) (right.step (184 : Fin 290)) d221_0 i
  have d222_0 : ∀ i : Fin 512, (left.states 222).mem "vsqrt_24" i.val=(right.states 216).mem "candidate_vsqrt_24" i.val := by
    intro i
    have lf := original_read M initial left (221 : Fin 290) 222 i.val (by decide) (by decide)
    change (left.states 222).mem "vsqrt_24" i.val=(left.states 222).mem "vsqrt_24" i.val at lf
    have rf := candidate_read M initial right (184 : Fin 290) 216 i.val (by decide) (by decide)
    change (right.states 216).mem "candidate_vsqrt_24" i.val=(right.states 185).mem "candidate_vsqrt_24" i.val at rf
    exact lf.trans ((v221 i).trans rf.symm)
  have v222 : ∀ i : Fin 512, (left.states 223).mem "vdiv_24" i.val=(right.states 217).mem "candidate_vdiv_24" i.val := by
    intro i
    exact pair222_same_run M (left.states 222) (right.states 216) (left.states 223) (right.states 217)
      (left.step (222 : Fin 290)) (right.step (216 : Fin 290)) d222_0 i
  have d223_0 : ∀ i : Fin 512, (left.states 223).mem "vdiv_24" i.val=(right.states 248).mem "candidate_vdiv_24" i.val := by
    intro i
    have lf := original_read M initial left (222 : Fin 290) 223 i.val (by decide) (by decide)
    change (left.states 223).mem "vdiv_24" i.val=(left.states 223).mem "vdiv_24" i.val at lf
    have rf := candidate_read M initial right (216 : Fin 290) 248 i.val (by decide) (by decide)
    change (right.states 248).mem "candidate_vdiv_24" i.val=(right.states 217).mem "candidate_vdiv_24" i.val at rf
    exact lf.trans ((v222 i).trans rf.symm)
  have v223 : ∀ i : Fin 512, (left.states 224).mem "vadd_24" i.val=(right.states 249).mem "candidate_vadd_24" i.val := by
    intro i
    exact pair223_same_run M (left.states 223) (right.states 248) (left.states 224) (right.states 249)
      (left.step (223 : Fin 290)) (right.step (248 : Fin 290)) d223_0 i
  have d224_0 : ∀ i : Fin 512, (left.states 224).mem "vmul_48" i.val=(right.states 280).mem "candidate_vmul_24" i.val := by
    intro i
    have lf := original_read M initial left (217 : Fin 290) 224 i.val (by decide) (by decide)
    change (left.states 224).mem "vmul_48" i.val=(left.states 218).mem "vmul_48" i.val at lf
    have rf := candidate_read M initial right (56 : Fin 290) 280 i.val (by decide) (by decide)
    change (right.states 280).mem "candidate_vmul_24" i.val=(right.states 57).mem "candidate_vmul_24" i.val at rf
    exact lf.trans ((v217 i).trans rf.symm)
  have d224_1 : ∀ i : Fin 512, (left.states 224).mem "vlerp_24" i.val=(right.states 280).mem "candidate_vlerp_24" i.val := by
    intro i
    have lf := original_read M initial left (218 : Fin 290) 224 i.val (by decide) (by decide)
    change (left.states 224).mem "vlerp_24" i.val=(left.states 219).mem "vlerp_24" i.val at lf
    have rf := candidate_read M initial right (88 : Fin 290) 280 i.val (by decide) (by decide)
    change (right.states 280).mem "candidate_vlerp_24" i.val=(right.states 89).mem "candidate_vlerp_24" i.val at rf
    exact lf.trans ((v218 i).trans rf.symm)
  have d224_2 : ∀ i : Fin 512, (left.states 224).mem "vadd_24" i.val=(right.states 280).mem "candidate_vadd_24" i.val := by
    intro i
    have lf := original_read M initial left (223 : Fin 290) 224 i.val (by decide) (by decide)
    change (left.states 224).mem "vadd_24" i.val=(left.states 224).mem "vadd_24" i.val at lf
    have rf := candidate_read M initial right (248 : Fin 290) 280 i.val (by decide) (by decide)
    change (right.states 280).mem "candidate_vadd_24" i.val=(right.states 249).mem "candidate_vadd_24" i.val at rf
    exact lf.trans ((v223 i).trans rf.symm)
  have v224 : ∀ i : Fin 512, (left.states 225).mem "vaddcdiv_24" i.val=(right.states 281).mem "candidate_vaddcdiv_24" i.val := by
    intro i
    exact pair224_same_run M (left.states 224) (right.states 280) (left.states 225) (right.states 281)
      (left.step (224 : Fin 290)) (right.step (280 : Fin 290)) d224_0 d224_1 d224_2 i
  have d225_0 : ∀ i : Fin 16384, (left.states 225).mem "input0" i.val=(right.states 25).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 225 i.val (by decide),
      candidate_input0_before M initial right 25 i.val (by decide)]
  have v225 : ∀ i : Fin 512, (left.states 226).mem "vto_copy_25" i.val=(right.states 26).mem "candidate_vto_copy_25" i.val := by
    intro i
    exact pair225_same_run M (left.states 225) (right.states 25) (left.states 226) (right.states 26)
      (left.step (225 : Fin 290)) (right.step (25 : Fin 290)) d225_0 i
  have d226_0 : ∀ i : Fin 16384, (left.states 226).mem "parameter0" i.val=(right.states 57).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 226 i.val (by decide),
      candidate_parameter0_before M initial right 57 i.val (by decide)]
  have v226 : ∀ i : Fin 512, (left.states 227).mem "vmul_50" i.val=(right.states 58).mem "candidate_vmul_25" i.val := by
    intro i
    exact pair226_same_run M (left.states 226) (right.states 57) (left.states 227) (right.states 58)
      (left.step (226 : Fin 290)) (right.step (57 : Fin 290)) d226_0 i
  have d227_0 : ∀ i : Fin 512, (left.states 227).mem "vto_copy_25" i.val=(right.states 89).mem "candidate_vto_copy_25" i.val := by
    intro i
    have lf := original_read M initial left (225 : Fin 290) 227 i.val (by decide) (by decide)
    change (left.states 227).mem "vto_copy_25" i.val=(left.states 226).mem "vto_copy_25" i.val at lf
    have rf := candidate_read M initial right (25 : Fin 290) 89 i.val (by decide) (by decide)
    change (right.states 89).mem "candidate_vto_copy_25" i.val=(right.states 26).mem "candidate_vto_copy_25" i.val at rf
    exact lf.trans ((v225 i).trans rf.symm)
  have v227 : ∀ i : Fin 512, (left.states 228).mem "vlerp_25" i.val=(right.states 90).mem "candidate_vlerp_25" i.val := by
    intro i
    exact pair227_same_run M (left.states 227) (right.states 89) (left.states 228) (right.states 90)
      (left.step (227 : Fin 290)) (right.step (89 : Fin 290)) d227_0 i
  have v228 : ∀ i : Fin 512, (left.states 229).mem "vmul_51" i.val=(right.states 122).mem "candidate_vmul_57" i.val := by
    intro i
    exact pair228_same_run M (left.states 228) (right.states 121) (left.states 229) (right.states 122)
      (left.step (228 : Fin 290)) (right.step (121 : Fin 290))  i
  have d229_0 : ∀ i : Fin 512, (left.states 229).mem "vmul_51" i.val=(right.states 153).mem "candidate_vmul_57" i.val := by
    intro i
    have lf := original_read M initial left (228 : Fin 290) 229 i.val (by decide) (by decide)
    change (left.states 229).mem "vmul_51" i.val=(left.states 229).mem "vmul_51" i.val at lf
    have rf := candidate_read M initial right (121 : Fin 290) 153 i.val (by decide) (by decide)
    change (right.states 153).mem "candidate_vmul_57" i.val=(right.states 122).mem "candidate_vmul_57" i.val at rf
    exact lf.trans ((v228 i).trans rf.symm)
  have d229_1 : ∀ i : Fin 512, (left.states 229).mem "vto_copy_25" i.val=(right.states 153).mem "candidate_vto_copy_25" i.val := by
    intro i
    have lf := original_read M initial left (225 : Fin 290) 229 i.val (by decide) (by decide)
    change (left.states 229).mem "vto_copy_25" i.val=(left.states 226).mem "vto_copy_25" i.val at lf
    have rf := candidate_read M initial right (25 : Fin 290) 153 i.val (by decide) (by decide)
    change (right.states 153).mem "candidate_vto_copy_25" i.val=(right.states 26).mem "candidate_vto_copy_25" i.val at rf
    exact lf.trans ((v225 i).trans rf.symm)
  have v229 : ∀ i : Fin 512, (left.states 230).mem "vaddcmul_25" i.val=(right.states 154).mem "candidate_vaddcmul_25" i.val := by
    intro i
    exact pair229_same_run M (left.states 229) (right.states 153) (left.states 230) (right.states 154)
      (left.step (229 : Fin 290)) (right.step (153 : Fin 290)) d229_0 d229_1 i
  have d230_0 : ∀ i : Fin 512, (left.states 230).mem "vaddcmul_25" i.val=(right.states 185).mem "candidate_vaddcmul_25" i.val := by
    intro i
    have lf := original_read M initial left (229 : Fin 290) 230 i.val (by decide) (by decide)
    change (left.states 230).mem "vaddcmul_25" i.val=(left.states 230).mem "vaddcmul_25" i.val at lf
    have rf := candidate_read M initial right (153 : Fin 290) 185 i.val (by decide) (by decide)
    change (right.states 185).mem "candidate_vaddcmul_25" i.val=(right.states 154).mem "candidate_vaddcmul_25" i.val at rf
    exact lf.trans ((v229 i).trans rf.symm)
  have v230 : ∀ i : Fin 512, (left.states 231).mem "vsqrt_25" i.val=(right.states 186).mem "candidate_vsqrt_25" i.val := by
    intro i
    exact pair230_same_run M (left.states 230) (right.states 185) (left.states 231) (right.states 186)
      (left.step (230 : Fin 290)) (right.step (185 : Fin 290)) d230_0 i
  have d231_0 : ∀ i : Fin 512, (left.states 231).mem "vsqrt_25" i.val=(right.states 217).mem "candidate_vsqrt_25" i.val := by
    intro i
    have lf := original_read M initial left (230 : Fin 290) 231 i.val (by decide) (by decide)
    change (left.states 231).mem "vsqrt_25" i.val=(left.states 231).mem "vsqrt_25" i.val at lf
    have rf := candidate_read M initial right (185 : Fin 290) 217 i.val (by decide) (by decide)
    change (right.states 217).mem "candidate_vsqrt_25" i.val=(right.states 186).mem "candidate_vsqrt_25" i.val at rf
    exact lf.trans ((v230 i).trans rf.symm)
  have v231 : ∀ i : Fin 512, (left.states 232).mem "vdiv_25" i.val=(right.states 218).mem "candidate_vdiv_25" i.val := by
    intro i
    exact pair231_same_run M (left.states 231) (right.states 217) (left.states 232) (right.states 218)
      (left.step (231 : Fin 290)) (right.step (217 : Fin 290)) d231_0 i
  have d232_0 : ∀ i : Fin 512, (left.states 232).mem "vdiv_25" i.val=(right.states 249).mem "candidate_vdiv_25" i.val := by
    intro i
    have lf := original_read M initial left (231 : Fin 290) 232 i.val (by decide) (by decide)
    change (left.states 232).mem "vdiv_25" i.val=(left.states 232).mem "vdiv_25" i.val at lf
    have rf := candidate_read M initial right (217 : Fin 290) 249 i.val (by decide) (by decide)
    change (right.states 249).mem "candidate_vdiv_25" i.val=(right.states 218).mem "candidate_vdiv_25" i.val at rf
    exact lf.trans ((v231 i).trans rf.symm)
  have v232 : ∀ i : Fin 512, (left.states 233).mem "vadd_25" i.val=(right.states 250).mem "candidate_vadd_25" i.val := by
    intro i
    exact pair232_same_run M (left.states 232) (right.states 249) (left.states 233) (right.states 250)
      (left.step (232 : Fin 290)) (right.step (249 : Fin 290)) d232_0 i
  have d233_0 : ∀ i : Fin 512, (left.states 233).mem "vmul_50" i.val=(right.states 281).mem "candidate_vmul_25" i.val := by
    intro i
    have lf := original_read M initial left (226 : Fin 290) 233 i.val (by decide) (by decide)
    change (left.states 233).mem "vmul_50" i.val=(left.states 227).mem "vmul_50" i.val at lf
    have rf := candidate_read M initial right (57 : Fin 290) 281 i.val (by decide) (by decide)
    change (right.states 281).mem "candidate_vmul_25" i.val=(right.states 58).mem "candidate_vmul_25" i.val at rf
    exact lf.trans ((v226 i).trans rf.symm)
  have d233_1 : ∀ i : Fin 512, (left.states 233).mem "vlerp_25" i.val=(right.states 281).mem "candidate_vlerp_25" i.val := by
    intro i
    have lf := original_read M initial left (227 : Fin 290) 233 i.val (by decide) (by decide)
    change (left.states 233).mem "vlerp_25" i.val=(left.states 228).mem "vlerp_25" i.val at lf
    have rf := candidate_read M initial right (89 : Fin 290) 281 i.val (by decide) (by decide)
    change (right.states 281).mem "candidate_vlerp_25" i.val=(right.states 90).mem "candidate_vlerp_25" i.val at rf
    exact lf.trans ((v227 i).trans rf.symm)
  have d233_2 : ∀ i : Fin 512, (left.states 233).mem "vadd_25" i.val=(right.states 281).mem "candidate_vadd_25" i.val := by
    intro i
    have lf := original_read M initial left (232 : Fin 290) 233 i.val (by decide) (by decide)
    change (left.states 233).mem "vadd_25" i.val=(left.states 233).mem "vadd_25" i.val at lf
    have rf := candidate_read M initial right (249 : Fin 290) 281 i.val (by decide) (by decide)
    change (right.states 281).mem "candidate_vadd_25" i.val=(right.states 250).mem "candidate_vadd_25" i.val at rf
    exact lf.trans ((v232 i).trans rf.symm)
  have v233 : ∀ i : Fin 512, (left.states 234).mem "vaddcdiv_25" i.val=(right.states 282).mem "candidate_vaddcdiv_25" i.val := by
    intro i
    exact pair233_same_run M (left.states 233) (right.states 281) (left.states 234) (right.states 282)
      (left.step (233 : Fin 290)) (right.step (281 : Fin 290)) d233_0 d233_1 d233_2 i
  have d234_0 : ∀ i : Fin 16384, (left.states 234).mem "input0" i.val=(right.states 26).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 234 i.val (by decide),
      candidate_input0_before M initial right 26 i.val (by decide)]
  have v234 : ∀ i : Fin 512, (left.states 235).mem "vto_copy_26" i.val=(right.states 27).mem "candidate_vto_copy_26" i.val := by
    intro i
    exact pair234_same_run M (left.states 234) (right.states 26) (left.states 235) (right.states 27)
      (left.step (234 : Fin 290)) (right.step (26 : Fin 290)) d234_0 i
  have d235_0 : ∀ i : Fin 16384, (left.states 235).mem "parameter0" i.val=(right.states 58).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 235 i.val (by decide),
      candidate_parameter0_before M initial right 58 i.val (by decide)]
  have v235 : ∀ i : Fin 512, (left.states 236).mem "vmul_52" i.val=(right.states 59).mem "candidate_vmul_26" i.val := by
    intro i
    exact pair235_same_run M (left.states 235) (right.states 58) (left.states 236) (right.states 59)
      (left.step (235 : Fin 290)) (right.step (58 : Fin 290)) d235_0 i
  have d236_0 : ∀ i : Fin 512, (left.states 236).mem "vto_copy_26" i.val=(right.states 90).mem "candidate_vto_copy_26" i.val := by
    intro i
    have lf := original_read M initial left (234 : Fin 290) 236 i.val (by decide) (by decide)
    change (left.states 236).mem "vto_copy_26" i.val=(left.states 235).mem "vto_copy_26" i.val at lf
    have rf := candidate_read M initial right (26 : Fin 290) 90 i.val (by decide) (by decide)
    change (right.states 90).mem "candidate_vto_copy_26" i.val=(right.states 27).mem "candidate_vto_copy_26" i.val at rf
    exact lf.trans ((v234 i).trans rf.symm)
  have v236 : ∀ i : Fin 512, (left.states 237).mem "vlerp_26" i.val=(right.states 91).mem "candidate_vlerp_26" i.val := by
    intro i
    exact pair236_same_run M (left.states 236) (right.states 90) (left.states 237) (right.states 91)
      (left.step (236 : Fin 290)) (right.step (90 : Fin 290)) d236_0 i
  have v237 : ∀ i : Fin 512, (left.states 238).mem "vmul_53" i.val=(right.states 123).mem "candidate_vmul_58" i.val := by
    intro i
    exact pair237_same_run M (left.states 237) (right.states 122) (left.states 238) (right.states 123)
      (left.step (237 : Fin 290)) (right.step (122 : Fin 290))  i
  have d238_0 : ∀ i : Fin 512, (left.states 238).mem "vmul_53" i.val=(right.states 154).mem "candidate_vmul_58" i.val := by
    intro i
    have lf := original_read M initial left (237 : Fin 290) 238 i.val (by decide) (by decide)
    change (left.states 238).mem "vmul_53" i.val=(left.states 238).mem "vmul_53" i.val at lf
    have rf := candidate_read M initial right (122 : Fin 290) 154 i.val (by decide) (by decide)
    change (right.states 154).mem "candidate_vmul_58" i.val=(right.states 123).mem "candidate_vmul_58" i.val at rf
    exact lf.trans ((v237 i).trans rf.symm)
  have d238_1 : ∀ i : Fin 512, (left.states 238).mem "vto_copy_26" i.val=(right.states 154).mem "candidate_vto_copy_26" i.val := by
    intro i
    have lf := original_read M initial left (234 : Fin 290) 238 i.val (by decide) (by decide)
    change (left.states 238).mem "vto_copy_26" i.val=(left.states 235).mem "vto_copy_26" i.val at lf
    have rf := candidate_read M initial right (26 : Fin 290) 154 i.val (by decide) (by decide)
    change (right.states 154).mem "candidate_vto_copy_26" i.val=(right.states 27).mem "candidate_vto_copy_26" i.val at rf
    exact lf.trans ((v234 i).trans rf.symm)
  have v238 : ∀ i : Fin 512, (left.states 239).mem "vaddcmul_26" i.val=(right.states 155).mem "candidate_vaddcmul_26" i.val := by
    intro i
    exact pair238_same_run M (left.states 238) (right.states 154) (left.states 239) (right.states 155)
      (left.step (238 : Fin 290)) (right.step (154 : Fin 290)) d238_0 d238_1 i
  have d239_0 : ∀ i : Fin 512, (left.states 239).mem "vaddcmul_26" i.val=(right.states 186).mem "candidate_vaddcmul_26" i.val := by
    intro i
    have lf := original_read M initial left (238 : Fin 290) 239 i.val (by decide) (by decide)
    change (left.states 239).mem "vaddcmul_26" i.val=(left.states 239).mem "vaddcmul_26" i.val at lf
    have rf := candidate_read M initial right (154 : Fin 290) 186 i.val (by decide) (by decide)
    change (right.states 186).mem "candidate_vaddcmul_26" i.val=(right.states 155).mem "candidate_vaddcmul_26" i.val at rf
    exact lf.trans ((v238 i).trans rf.symm)
  have v239 : ∀ i : Fin 512, (left.states 240).mem "vsqrt_26" i.val=(right.states 187).mem "candidate_vsqrt_26" i.val := by
    intro i
    exact pair239_same_run M (left.states 239) (right.states 186) (left.states 240) (right.states 187)
      (left.step (239 : Fin 290)) (right.step (186 : Fin 290)) d239_0 i
  have d240_0 : ∀ i : Fin 512, (left.states 240).mem "vsqrt_26" i.val=(right.states 218).mem "candidate_vsqrt_26" i.val := by
    intro i
    have lf := original_read M initial left (239 : Fin 290) 240 i.val (by decide) (by decide)
    change (left.states 240).mem "vsqrt_26" i.val=(left.states 240).mem "vsqrt_26" i.val at lf
    have rf := candidate_read M initial right (186 : Fin 290) 218 i.val (by decide) (by decide)
    change (right.states 218).mem "candidate_vsqrt_26" i.val=(right.states 187).mem "candidate_vsqrt_26" i.val at rf
    exact lf.trans ((v239 i).trans rf.symm)
  have v240 : ∀ i : Fin 512, (left.states 241).mem "vdiv_26" i.val=(right.states 219).mem "candidate_vdiv_26" i.val := by
    intro i
    exact pair240_same_run M (left.states 240) (right.states 218) (left.states 241) (right.states 219)
      (left.step (240 : Fin 290)) (right.step (218 : Fin 290)) d240_0 i
  have d241_0 : ∀ i : Fin 512, (left.states 241).mem "vdiv_26" i.val=(right.states 250).mem "candidate_vdiv_26" i.val := by
    intro i
    have lf := original_read M initial left (240 : Fin 290) 241 i.val (by decide) (by decide)
    change (left.states 241).mem "vdiv_26" i.val=(left.states 241).mem "vdiv_26" i.val at lf
    have rf := candidate_read M initial right (218 : Fin 290) 250 i.val (by decide) (by decide)
    change (right.states 250).mem "candidate_vdiv_26" i.val=(right.states 219).mem "candidate_vdiv_26" i.val at rf
    exact lf.trans ((v240 i).trans rf.symm)
  have v241 : ∀ i : Fin 512, (left.states 242).mem "vadd_26" i.val=(right.states 251).mem "candidate_vadd_26" i.val := by
    intro i
    exact pair241_same_run M (left.states 241) (right.states 250) (left.states 242) (right.states 251)
      (left.step (241 : Fin 290)) (right.step (250 : Fin 290)) d241_0 i
  have d242_0 : ∀ i : Fin 512, (left.states 242).mem "vmul_52" i.val=(right.states 282).mem "candidate_vmul_26" i.val := by
    intro i
    have lf := original_read M initial left (235 : Fin 290) 242 i.val (by decide) (by decide)
    change (left.states 242).mem "vmul_52" i.val=(left.states 236).mem "vmul_52" i.val at lf
    have rf := candidate_read M initial right (58 : Fin 290) 282 i.val (by decide) (by decide)
    change (right.states 282).mem "candidate_vmul_26" i.val=(right.states 59).mem "candidate_vmul_26" i.val at rf
    exact lf.trans ((v235 i).trans rf.symm)
  have d242_1 : ∀ i : Fin 512, (left.states 242).mem "vlerp_26" i.val=(right.states 282).mem "candidate_vlerp_26" i.val := by
    intro i
    have lf := original_read M initial left (236 : Fin 290) 242 i.val (by decide) (by decide)
    change (left.states 242).mem "vlerp_26" i.val=(left.states 237).mem "vlerp_26" i.val at lf
    have rf := candidate_read M initial right (90 : Fin 290) 282 i.val (by decide) (by decide)
    change (right.states 282).mem "candidate_vlerp_26" i.val=(right.states 91).mem "candidate_vlerp_26" i.val at rf
    exact lf.trans ((v236 i).trans rf.symm)
  have d242_2 : ∀ i : Fin 512, (left.states 242).mem "vadd_26" i.val=(right.states 282).mem "candidate_vadd_26" i.val := by
    intro i
    have lf := original_read M initial left (241 : Fin 290) 242 i.val (by decide) (by decide)
    change (left.states 242).mem "vadd_26" i.val=(left.states 242).mem "vadd_26" i.val at lf
    have rf := candidate_read M initial right (250 : Fin 290) 282 i.val (by decide) (by decide)
    change (right.states 282).mem "candidate_vadd_26" i.val=(right.states 251).mem "candidate_vadd_26" i.val at rf
    exact lf.trans ((v241 i).trans rf.symm)
  have v242 : ∀ i : Fin 512, (left.states 243).mem "vaddcdiv_26" i.val=(right.states 283).mem "candidate_vaddcdiv_26" i.val := by
    intro i
    exact pair242_same_run M (left.states 242) (right.states 282) (left.states 243) (right.states 283)
      (left.step (242 : Fin 290)) (right.step (282 : Fin 290)) d242_0 d242_1 d242_2 i
  have d243_0 : ∀ i : Fin 16384, (left.states 243).mem "input0" i.val=(right.states 27).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 243 i.val (by decide),
      candidate_input0_before M initial right 27 i.val (by decide)]
  have v243 : ∀ i : Fin 512, (left.states 244).mem "vto_copy_27" i.val=(right.states 28).mem "candidate_vto_copy_27" i.val := by
    intro i
    exact pair243_same_run M (left.states 243) (right.states 27) (left.states 244) (right.states 28)
      (left.step (243 : Fin 290)) (right.step (27 : Fin 290)) d243_0 i
  have d244_0 : ∀ i : Fin 16384, (left.states 244).mem "parameter0" i.val=(right.states 59).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 244 i.val (by decide),
      candidate_parameter0_before M initial right 59 i.val (by decide)]
  have v244 : ∀ i : Fin 512, (left.states 245).mem "vmul_54" i.val=(right.states 60).mem "candidate_vmul_27" i.val := by
    intro i
    exact pair244_same_run M (left.states 244) (right.states 59) (left.states 245) (right.states 60)
      (left.step (244 : Fin 290)) (right.step (59 : Fin 290)) d244_0 i
  have d245_0 : ∀ i : Fin 512, (left.states 245).mem "vto_copy_27" i.val=(right.states 91).mem "candidate_vto_copy_27" i.val := by
    intro i
    have lf := original_read M initial left (243 : Fin 290) 245 i.val (by decide) (by decide)
    change (left.states 245).mem "vto_copy_27" i.val=(left.states 244).mem "vto_copy_27" i.val at lf
    have rf := candidate_read M initial right (27 : Fin 290) 91 i.val (by decide) (by decide)
    change (right.states 91).mem "candidate_vto_copy_27" i.val=(right.states 28).mem "candidate_vto_copy_27" i.val at rf
    exact lf.trans ((v243 i).trans rf.symm)
  have v245 : ∀ i : Fin 512, (left.states 246).mem "vlerp_27" i.val=(right.states 92).mem "candidate_vlerp_27" i.val := by
    intro i
    exact pair245_same_run M (left.states 245) (right.states 91) (left.states 246) (right.states 92)
      (left.step (245 : Fin 290)) (right.step (91 : Fin 290)) d245_0 i
  have v246 : ∀ i : Fin 512, (left.states 247).mem "vmul_55" i.val=(right.states 124).mem "candidate_vmul_59" i.val := by
    intro i
    exact pair246_same_run M (left.states 246) (right.states 123) (left.states 247) (right.states 124)
      (left.step (246 : Fin 290)) (right.step (123 : Fin 290))  i
  have d247_0 : ∀ i : Fin 512, (left.states 247).mem "vmul_55" i.val=(right.states 155).mem "candidate_vmul_59" i.val := by
    intro i
    have lf := original_read M initial left (246 : Fin 290) 247 i.val (by decide) (by decide)
    change (left.states 247).mem "vmul_55" i.val=(left.states 247).mem "vmul_55" i.val at lf
    have rf := candidate_read M initial right (123 : Fin 290) 155 i.val (by decide) (by decide)
    change (right.states 155).mem "candidate_vmul_59" i.val=(right.states 124).mem "candidate_vmul_59" i.val at rf
    exact lf.trans ((v246 i).trans rf.symm)
  have d247_1 : ∀ i : Fin 512, (left.states 247).mem "vto_copy_27" i.val=(right.states 155).mem "candidate_vto_copy_27" i.val := by
    intro i
    have lf := original_read M initial left (243 : Fin 290) 247 i.val (by decide) (by decide)
    change (left.states 247).mem "vto_copy_27" i.val=(left.states 244).mem "vto_copy_27" i.val at lf
    have rf := candidate_read M initial right (27 : Fin 290) 155 i.val (by decide) (by decide)
    change (right.states 155).mem "candidate_vto_copy_27" i.val=(right.states 28).mem "candidate_vto_copy_27" i.val at rf
    exact lf.trans ((v243 i).trans rf.symm)
  have v247 : ∀ i : Fin 512, (left.states 248).mem "vaddcmul_27" i.val=(right.states 156).mem "candidate_vaddcmul_27" i.val := by
    intro i
    exact pair247_same_run M (left.states 247) (right.states 155) (left.states 248) (right.states 156)
      (left.step (247 : Fin 290)) (right.step (155 : Fin 290)) d247_0 d247_1 i
  have d248_0 : ∀ i : Fin 512, (left.states 248).mem "vaddcmul_27" i.val=(right.states 187).mem "candidate_vaddcmul_27" i.val := by
    intro i
    have lf := original_read M initial left (247 : Fin 290) 248 i.val (by decide) (by decide)
    change (left.states 248).mem "vaddcmul_27" i.val=(left.states 248).mem "vaddcmul_27" i.val at lf
    have rf := candidate_read M initial right (155 : Fin 290) 187 i.val (by decide) (by decide)
    change (right.states 187).mem "candidate_vaddcmul_27" i.val=(right.states 156).mem "candidate_vaddcmul_27" i.val at rf
    exact lf.trans ((v247 i).trans rf.symm)
  have v248 : ∀ i : Fin 512, (left.states 249).mem "vsqrt_27" i.val=(right.states 188).mem "candidate_vsqrt_27" i.val := by
    intro i
    exact pair248_same_run M (left.states 248) (right.states 187) (left.states 249) (right.states 188)
      (left.step (248 : Fin 290)) (right.step (187 : Fin 290)) d248_0 i
  have d249_0 : ∀ i : Fin 512, (left.states 249).mem "vsqrt_27" i.val=(right.states 219).mem "candidate_vsqrt_27" i.val := by
    intro i
    have lf := original_read M initial left (248 : Fin 290) 249 i.val (by decide) (by decide)
    change (left.states 249).mem "vsqrt_27" i.val=(left.states 249).mem "vsqrt_27" i.val at lf
    have rf := candidate_read M initial right (187 : Fin 290) 219 i.val (by decide) (by decide)
    change (right.states 219).mem "candidate_vsqrt_27" i.val=(right.states 188).mem "candidate_vsqrt_27" i.val at rf
    exact lf.trans ((v248 i).trans rf.symm)
  have v249 : ∀ i : Fin 512, (left.states 250).mem "vdiv_27" i.val=(right.states 220).mem "candidate_vdiv_27" i.val := by
    intro i
    exact pair249_same_run M (left.states 249) (right.states 219) (left.states 250) (right.states 220)
      (left.step (249 : Fin 290)) (right.step (219 : Fin 290)) d249_0 i
  have d250_0 : ∀ i : Fin 512, (left.states 250).mem "vdiv_27" i.val=(right.states 251).mem "candidate_vdiv_27" i.val := by
    intro i
    have lf := original_read M initial left (249 : Fin 290) 250 i.val (by decide) (by decide)
    change (left.states 250).mem "vdiv_27" i.val=(left.states 250).mem "vdiv_27" i.val at lf
    have rf := candidate_read M initial right (219 : Fin 290) 251 i.val (by decide) (by decide)
    change (right.states 251).mem "candidate_vdiv_27" i.val=(right.states 220).mem "candidate_vdiv_27" i.val at rf
    exact lf.trans ((v249 i).trans rf.symm)
  have v250 : ∀ i : Fin 512, (left.states 251).mem "vadd_27" i.val=(right.states 252).mem "candidate_vadd_27" i.val := by
    intro i
    exact pair250_same_run M (left.states 250) (right.states 251) (left.states 251) (right.states 252)
      (left.step (250 : Fin 290)) (right.step (251 : Fin 290)) d250_0 i
  have d251_0 : ∀ i : Fin 512, (left.states 251).mem "vmul_54" i.val=(right.states 283).mem "candidate_vmul_27" i.val := by
    intro i
    have lf := original_read M initial left (244 : Fin 290) 251 i.val (by decide) (by decide)
    change (left.states 251).mem "vmul_54" i.val=(left.states 245).mem "vmul_54" i.val at lf
    have rf := candidate_read M initial right (59 : Fin 290) 283 i.val (by decide) (by decide)
    change (right.states 283).mem "candidate_vmul_27" i.val=(right.states 60).mem "candidate_vmul_27" i.val at rf
    exact lf.trans ((v244 i).trans rf.symm)
  have d251_1 : ∀ i : Fin 512, (left.states 251).mem "vlerp_27" i.val=(right.states 283).mem "candidate_vlerp_27" i.val := by
    intro i
    have lf := original_read M initial left (245 : Fin 290) 251 i.val (by decide) (by decide)
    change (left.states 251).mem "vlerp_27" i.val=(left.states 246).mem "vlerp_27" i.val at lf
    have rf := candidate_read M initial right (91 : Fin 290) 283 i.val (by decide) (by decide)
    change (right.states 283).mem "candidate_vlerp_27" i.val=(right.states 92).mem "candidate_vlerp_27" i.val at rf
    exact lf.trans ((v245 i).trans rf.symm)
  have d251_2 : ∀ i : Fin 512, (left.states 251).mem "vadd_27" i.val=(right.states 283).mem "candidate_vadd_27" i.val := by
    intro i
    have lf := original_read M initial left (250 : Fin 290) 251 i.val (by decide) (by decide)
    change (left.states 251).mem "vadd_27" i.val=(left.states 251).mem "vadd_27" i.val at lf
    have rf := candidate_read M initial right (251 : Fin 290) 283 i.val (by decide) (by decide)
    change (right.states 283).mem "candidate_vadd_27" i.val=(right.states 252).mem "candidate_vadd_27" i.val at rf
    exact lf.trans ((v250 i).trans rf.symm)
  have v251 : ∀ i : Fin 512, (left.states 252).mem "vaddcdiv_27" i.val=(right.states 284).mem "candidate_vaddcdiv_27" i.val := by
    intro i
    exact pair251_same_run M (left.states 251) (right.states 283) (left.states 252) (right.states 284)
      (left.step (251 : Fin 290)) (right.step (283 : Fin 290)) d251_0 d251_1 d251_2 i
  have d252_0 : ∀ i : Fin 16384, (left.states 252).mem "input0" i.val=(right.states 28).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 252 i.val (by decide),
      candidate_input0_before M initial right 28 i.val (by decide)]
  have v252 : ∀ i : Fin 512, (left.states 253).mem "vto_copy_28" i.val=(right.states 29).mem "candidate_vto_copy_28" i.val := by
    intro i
    exact pair252_same_run M (left.states 252) (right.states 28) (left.states 253) (right.states 29)
      (left.step (252 : Fin 290)) (right.step (28 : Fin 290)) d252_0 i
  have d253_0 : ∀ i : Fin 16384, (left.states 253).mem "parameter0" i.val=(right.states 60).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 253 i.val (by decide),
      candidate_parameter0_before M initial right 60 i.val (by decide)]
  have v253 : ∀ i : Fin 512, (left.states 254).mem "vmul_56" i.val=(right.states 61).mem "candidate_vmul_28" i.val := by
    intro i
    exact pair253_same_run M (left.states 253) (right.states 60) (left.states 254) (right.states 61)
      (left.step (253 : Fin 290)) (right.step (60 : Fin 290)) d253_0 i
  have d254_0 : ∀ i : Fin 512, (left.states 254).mem "vto_copy_28" i.val=(right.states 92).mem "candidate_vto_copy_28" i.val := by
    intro i
    have lf := original_read M initial left (252 : Fin 290) 254 i.val (by decide) (by decide)
    change (left.states 254).mem "vto_copy_28" i.val=(left.states 253).mem "vto_copy_28" i.val at lf
    have rf := candidate_read M initial right (28 : Fin 290) 92 i.val (by decide) (by decide)
    change (right.states 92).mem "candidate_vto_copy_28" i.val=(right.states 29).mem "candidate_vto_copy_28" i.val at rf
    exact lf.trans ((v252 i).trans rf.symm)
  have v254 : ∀ i : Fin 512, (left.states 255).mem "vlerp_28" i.val=(right.states 93).mem "candidate_vlerp_28" i.val := by
    intro i
    exact pair254_same_run M (left.states 254) (right.states 92) (left.states 255) (right.states 93)
      (left.step (254 : Fin 290)) (right.step (92 : Fin 290)) d254_0 i
  have v255 : ∀ i : Fin 512, (left.states 256).mem "vmul_57" i.val=(right.states 125).mem "candidate_vmul_60" i.val := by
    intro i
    exact pair255_same_run M (left.states 255) (right.states 124) (left.states 256) (right.states 125)
      (left.step (255 : Fin 290)) (right.step (124 : Fin 290))  i
  have d256_0 : ∀ i : Fin 512, (left.states 256).mem "vmul_57" i.val=(right.states 156).mem "candidate_vmul_60" i.val := by
    intro i
    have lf := original_read M initial left (255 : Fin 290) 256 i.val (by decide) (by decide)
    change (left.states 256).mem "vmul_57" i.val=(left.states 256).mem "vmul_57" i.val at lf
    have rf := candidate_read M initial right (124 : Fin 290) 156 i.val (by decide) (by decide)
    change (right.states 156).mem "candidate_vmul_60" i.val=(right.states 125).mem "candidate_vmul_60" i.val at rf
    exact lf.trans ((v255 i).trans rf.symm)
  have d256_1 : ∀ i : Fin 512, (left.states 256).mem "vto_copy_28" i.val=(right.states 156).mem "candidate_vto_copy_28" i.val := by
    intro i
    have lf := original_read M initial left (252 : Fin 290) 256 i.val (by decide) (by decide)
    change (left.states 256).mem "vto_copy_28" i.val=(left.states 253).mem "vto_copy_28" i.val at lf
    have rf := candidate_read M initial right (28 : Fin 290) 156 i.val (by decide) (by decide)
    change (right.states 156).mem "candidate_vto_copy_28" i.val=(right.states 29).mem "candidate_vto_copy_28" i.val at rf
    exact lf.trans ((v252 i).trans rf.symm)
  have v256 : ∀ i : Fin 512, (left.states 257).mem "vaddcmul_28" i.val=(right.states 157).mem "candidate_vaddcmul_28" i.val := by
    intro i
    exact pair256_same_run M (left.states 256) (right.states 156) (left.states 257) (right.states 157)
      (left.step (256 : Fin 290)) (right.step (156 : Fin 290)) d256_0 d256_1 i
  have d257_0 : ∀ i : Fin 512, (left.states 257).mem "vaddcmul_28" i.val=(right.states 188).mem "candidate_vaddcmul_28" i.val := by
    intro i
    have lf := original_read M initial left (256 : Fin 290) 257 i.val (by decide) (by decide)
    change (left.states 257).mem "vaddcmul_28" i.val=(left.states 257).mem "vaddcmul_28" i.val at lf
    have rf := candidate_read M initial right (156 : Fin 290) 188 i.val (by decide) (by decide)
    change (right.states 188).mem "candidate_vaddcmul_28" i.val=(right.states 157).mem "candidate_vaddcmul_28" i.val at rf
    exact lf.trans ((v256 i).trans rf.symm)
  have v257 : ∀ i : Fin 512, (left.states 258).mem "vsqrt_28" i.val=(right.states 189).mem "candidate_vsqrt_28" i.val := by
    intro i
    exact pair257_same_run M (left.states 257) (right.states 188) (left.states 258) (right.states 189)
      (left.step (257 : Fin 290)) (right.step (188 : Fin 290)) d257_0 i
  have d258_0 : ∀ i : Fin 512, (left.states 258).mem "vsqrt_28" i.val=(right.states 220).mem "candidate_vsqrt_28" i.val := by
    intro i
    have lf := original_read M initial left (257 : Fin 290) 258 i.val (by decide) (by decide)
    change (left.states 258).mem "vsqrt_28" i.val=(left.states 258).mem "vsqrt_28" i.val at lf
    have rf := candidate_read M initial right (188 : Fin 290) 220 i.val (by decide) (by decide)
    change (right.states 220).mem "candidate_vsqrt_28" i.val=(right.states 189).mem "candidate_vsqrt_28" i.val at rf
    exact lf.trans ((v257 i).trans rf.symm)
  have v258 : ∀ i : Fin 512, (left.states 259).mem "vdiv_28" i.val=(right.states 221).mem "candidate_vdiv_28" i.val := by
    intro i
    exact pair258_same_run M (left.states 258) (right.states 220) (left.states 259) (right.states 221)
      (left.step (258 : Fin 290)) (right.step (220 : Fin 290)) d258_0 i
  have d259_0 : ∀ i : Fin 512, (left.states 259).mem "vdiv_28" i.val=(right.states 252).mem "candidate_vdiv_28" i.val := by
    intro i
    have lf := original_read M initial left (258 : Fin 290) 259 i.val (by decide) (by decide)
    change (left.states 259).mem "vdiv_28" i.val=(left.states 259).mem "vdiv_28" i.val at lf
    have rf := candidate_read M initial right (220 : Fin 290) 252 i.val (by decide) (by decide)
    change (right.states 252).mem "candidate_vdiv_28" i.val=(right.states 221).mem "candidate_vdiv_28" i.val at rf
    exact lf.trans ((v258 i).trans rf.symm)
  have v259 : ∀ i : Fin 512, (left.states 260).mem "vadd_28" i.val=(right.states 253).mem "candidate_vadd_28" i.val := by
    intro i
    exact pair259_same_run M (left.states 259) (right.states 252) (left.states 260) (right.states 253)
      (left.step (259 : Fin 290)) (right.step (252 : Fin 290)) d259_0 i
  have d260_0 : ∀ i : Fin 512, (left.states 260).mem "vmul_56" i.val=(right.states 284).mem "candidate_vmul_28" i.val := by
    intro i
    have lf := original_read M initial left (253 : Fin 290) 260 i.val (by decide) (by decide)
    change (left.states 260).mem "vmul_56" i.val=(left.states 254).mem "vmul_56" i.val at lf
    have rf := candidate_read M initial right (60 : Fin 290) 284 i.val (by decide) (by decide)
    change (right.states 284).mem "candidate_vmul_28" i.val=(right.states 61).mem "candidate_vmul_28" i.val at rf
    exact lf.trans ((v253 i).trans rf.symm)
  have d260_1 : ∀ i : Fin 512, (left.states 260).mem "vlerp_28" i.val=(right.states 284).mem "candidate_vlerp_28" i.val := by
    intro i
    have lf := original_read M initial left (254 : Fin 290) 260 i.val (by decide) (by decide)
    change (left.states 260).mem "vlerp_28" i.val=(left.states 255).mem "vlerp_28" i.val at lf
    have rf := candidate_read M initial right (92 : Fin 290) 284 i.val (by decide) (by decide)
    change (right.states 284).mem "candidate_vlerp_28" i.val=(right.states 93).mem "candidate_vlerp_28" i.val at rf
    exact lf.trans ((v254 i).trans rf.symm)
  have d260_2 : ∀ i : Fin 512, (left.states 260).mem "vadd_28" i.val=(right.states 284).mem "candidate_vadd_28" i.val := by
    intro i
    have lf := original_read M initial left (259 : Fin 290) 260 i.val (by decide) (by decide)
    change (left.states 260).mem "vadd_28" i.val=(left.states 260).mem "vadd_28" i.val at lf
    have rf := candidate_read M initial right (252 : Fin 290) 284 i.val (by decide) (by decide)
    change (right.states 284).mem "candidate_vadd_28" i.val=(right.states 253).mem "candidate_vadd_28" i.val at rf
    exact lf.trans ((v259 i).trans rf.symm)
  have v260 : ∀ i : Fin 512, (left.states 261).mem "vaddcdiv_28" i.val=(right.states 285).mem "candidate_vaddcdiv_28" i.val := by
    intro i
    exact pair260_same_run M (left.states 260) (right.states 284) (left.states 261) (right.states 285)
      (left.step (260 : Fin 290)) (right.step (284 : Fin 290)) d260_0 d260_1 d260_2 i
  have d261_0 : ∀ i : Fin 16384, (left.states 261).mem "input0" i.val=(right.states 29).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 261 i.val (by decide),
      candidate_input0_before M initial right 29 i.val (by decide)]
  have v261 : ∀ i : Fin 512, (left.states 262).mem "vto_copy_29" i.val=(right.states 30).mem "candidate_vto_copy_29" i.val := by
    intro i
    exact pair261_same_run M (left.states 261) (right.states 29) (left.states 262) (right.states 30)
      (left.step (261 : Fin 290)) (right.step (29 : Fin 290)) d261_0 i
  have d262_0 : ∀ i : Fin 16384, (left.states 262).mem "parameter0" i.val=(right.states 61).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 262 i.val (by decide),
      candidate_parameter0_before M initial right 61 i.val (by decide)]
  have v262 : ∀ i : Fin 512, (left.states 263).mem "vmul_58" i.val=(right.states 62).mem "candidate_vmul_29" i.val := by
    intro i
    exact pair262_same_run M (left.states 262) (right.states 61) (left.states 263) (right.states 62)
      (left.step (262 : Fin 290)) (right.step (61 : Fin 290)) d262_0 i
  have d263_0 : ∀ i : Fin 512, (left.states 263).mem "vto_copy_29" i.val=(right.states 93).mem "candidate_vto_copy_29" i.val := by
    intro i
    have lf := original_read M initial left (261 : Fin 290) 263 i.val (by decide) (by decide)
    change (left.states 263).mem "vto_copy_29" i.val=(left.states 262).mem "vto_copy_29" i.val at lf
    have rf := candidate_read M initial right (29 : Fin 290) 93 i.val (by decide) (by decide)
    change (right.states 93).mem "candidate_vto_copy_29" i.val=(right.states 30).mem "candidate_vto_copy_29" i.val at rf
    exact lf.trans ((v261 i).trans rf.symm)
  have v263 : ∀ i : Fin 512, (left.states 264).mem "vlerp_29" i.val=(right.states 94).mem "candidate_vlerp_29" i.val := by
    intro i
    exact pair263_same_run M (left.states 263) (right.states 93) (left.states 264) (right.states 94)
      (left.step (263 : Fin 290)) (right.step (93 : Fin 290)) d263_0 i
  have v264 : ∀ i : Fin 512, (left.states 265).mem "vmul_59" i.val=(right.states 126).mem "candidate_vmul_61" i.val := by
    intro i
    exact pair264_same_run M (left.states 264) (right.states 125) (left.states 265) (right.states 126)
      (left.step (264 : Fin 290)) (right.step (125 : Fin 290))  i
  have d265_0 : ∀ i : Fin 512, (left.states 265).mem "vmul_59" i.val=(right.states 157).mem "candidate_vmul_61" i.val := by
    intro i
    have lf := original_read M initial left (264 : Fin 290) 265 i.val (by decide) (by decide)
    change (left.states 265).mem "vmul_59" i.val=(left.states 265).mem "vmul_59" i.val at lf
    have rf := candidate_read M initial right (125 : Fin 290) 157 i.val (by decide) (by decide)
    change (right.states 157).mem "candidate_vmul_61" i.val=(right.states 126).mem "candidate_vmul_61" i.val at rf
    exact lf.trans ((v264 i).trans rf.symm)
  have d265_1 : ∀ i : Fin 512, (left.states 265).mem "vto_copy_29" i.val=(right.states 157).mem "candidate_vto_copy_29" i.val := by
    intro i
    have lf := original_read M initial left (261 : Fin 290) 265 i.val (by decide) (by decide)
    change (left.states 265).mem "vto_copy_29" i.val=(left.states 262).mem "vto_copy_29" i.val at lf
    have rf := candidate_read M initial right (29 : Fin 290) 157 i.val (by decide) (by decide)
    change (right.states 157).mem "candidate_vto_copy_29" i.val=(right.states 30).mem "candidate_vto_copy_29" i.val at rf
    exact lf.trans ((v261 i).trans rf.symm)
  have v265 : ∀ i : Fin 512, (left.states 266).mem "vaddcmul_29" i.val=(right.states 158).mem "candidate_vaddcmul_29" i.val := by
    intro i
    exact pair265_same_run M (left.states 265) (right.states 157) (left.states 266) (right.states 158)
      (left.step (265 : Fin 290)) (right.step (157 : Fin 290)) d265_0 d265_1 i
  have d266_0 : ∀ i : Fin 512, (left.states 266).mem "vaddcmul_29" i.val=(right.states 189).mem "candidate_vaddcmul_29" i.val := by
    intro i
    have lf := original_read M initial left (265 : Fin 290) 266 i.val (by decide) (by decide)
    change (left.states 266).mem "vaddcmul_29" i.val=(left.states 266).mem "vaddcmul_29" i.val at lf
    have rf := candidate_read M initial right (157 : Fin 290) 189 i.val (by decide) (by decide)
    change (right.states 189).mem "candidate_vaddcmul_29" i.val=(right.states 158).mem "candidate_vaddcmul_29" i.val at rf
    exact lf.trans ((v265 i).trans rf.symm)
  have v266 : ∀ i : Fin 512, (left.states 267).mem "vsqrt_29" i.val=(right.states 190).mem "candidate_vsqrt_29" i.val := by
    intro i
    exact pair266_same_run M (left.states 266) (right.states 189) (left.states 267) (right.states 190)
      (left.step (266 : Fin 290)) (right.step (189 : Fin 290)) d266_0 i
  have d267_0 : ∀ i : Fin 512, (left.states 267).mem "vsqrt_29" i.val=(right.states 221).mem "candidate_vsqrt_29" i.val := by
    intro i
    have lf := original_read M initial left (266 : Fin 290) 267 i.val (by decide) (by decide)
    change (left.states 267).mem "vsqrt_29" i.val=(left.states 267).mem "vsqrt_29" i.val at lf
    have rf := candidate_read M initial right (189 : Fin 290) 221 i.val (by decide) (by decide)
    change (right.states 221).mem "candidate_vsqrt_29" i.val=(right.states 190).mem "candidate_vsqrt_29" i.val at rf
    exact lf.trans ((v266 i).trans rf.symm)
  have v267 : ∀ i : Fin 512, (left.states 268).mem "vdiv_29" i.val=(right.states 222).mem "candidate_vdiv_29" i.val := by
    intro i
    exact pair267_same_run M (left.states 267) (right.states 221) (left.states 268) (right.states 222)
      (left.step (267 : Fin 290)) (right.step (221 : Fin 290)) d267_0 i
  have d268_0 : ∀ i : Fin 512, (left.states 268).mem "vdiv_29" i.val=(right.states 253).mem "candidate_vdiv_29" i.val := by
    intro i
    have lf := original_read M initial left (267 : Fin 290) 268 i.val (by decide) (by decide)
    change (left.states 268).mem "vdiv_29" i.val=(left.states 268).mem "vdiv_29" i.val at lf
    have rf := candidate_read M initial right (221 : Fin 290) 253 i.val (by decide) (by decide)
    change (right.states 253).mem "candidate_vdiv_29" i.val=(right.states 222).mem "candidate_vdiv_29" i.val at rf
    exact lf.trans ((v267 i).trans rf.symm)
  have v268 : ∀ i : Fin 512, (left.states 269).mem "vadd_29" i.val=(right.states 254).mem "candidate_vadd_29" i.val := by
    intro i
    exact pair268_same_run M (left.states 268) (right.states 253) (left.states 269) (right.states 254)
      (left.step (268 : Fin 290)) (right.step (253 : Fin 290)) d268_0 i
  have d269_0 : ∀ i : Fin 512, (left.states 269).mem "vmul_58" i.val=(right.states 285).mem "candidate_vmul_29" i.val := by
    intro i
    have lf := original_read M initial left (262 : Fin 290) 269 i.val (by decide) (by decide)
    change (left.states 269).mem "vmul_58" i.val=(left.states 263).mem "vmul_58" i.val at lf
    have rf := candidate_read M initial right (61 : Fin 290) 285 i.val (by decide) (by decide)
    change (right.states 285).mem "candidate_vmul_29" i.val=(right.states 62).mem "candidate_vmul_29" i.val at rf
    exact lf.trans ((v262 i).trans rf.symm)
  have d269_1 : ∀ i : Fin 512, (left.states 269).mem "vlerp_29" i.val=(right.states 285).mem "candidate_vlerp_29" i.val := by
    intro i
    have lf := original_read M initial left (263 : Fin 290) 269 i.val (by decide) (by decide)
    change (left.states 269).mem "vlerp_29" i.val=(left.states 264).mem "vlerp_29" i.val at lf
    have rf := candidate_read M initial right (93 : Fin 290) 285 i.val (by decide) (by decide)
    change (right.states 285).mem "candidate_vlerp_29" i.val=(right.states 94).mem "candidate_vlerp_29" i.val at rf
    exact lf.trans ((v263 i).trans rf.symm)
  have d269_2 : ∀ i : Fin 512, (left.states 269).mem "vadd_29" i.val=(right.states 285).mem "candidate_vadd_29" i.val := by
    intro i
    have lf := original_read M initial left (268 : Fin 290) 269 i.val (by decide) (by decide)
    change (left.states 269).mem "vadd_29" i.val=(left.states 269).mem "vadd_29" i.val at lf
    have rf := candidate_read M initial right (253 : Fin 290) 285 i.val (by decide) (by decide)
    change (right.states 285).mem "candidate_vadd_29" i.val=(right.states 254).mem "candidate_vadd_29" i.val at rf
    exact lf.trans ((v268 i).trans rf.symm)
  have v269 : ∀ i : Fin 512, (left.states 270).mem "vaddcdiv_29" i.val=(right.states 286).mem "candidate_vaddcdiv_29" i.val := by
    intro i
    exact pair269_same_run M (left.states 269) (right.states 285) (left.states 270) (right.states 286)
      (left.step (269 : Fin 290)) (right.step (285 : Fin 290)) d269_0 d269_1 d269_2 i
  have d270_0 : ∀ i : Fin 16384, (left.states 270).mem "input0" i.val=(right.states 30).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 270 i.val (by decide),
      candidate_input0_before M initial right 30 i.val (by decide)]
  have v270 : ∀ i : Fin 512, (left.states 271).mem "vto_copy_30" i.val=(right.states 31).mem "candidate_vto_copy_30" i.val := by
    intro i
    exact pair270_same_run M (left.states 270) (right.states 30) (left.states 271) (right.states 31)
      (left.step (270 : Fin 290)) (right.step (30 : Fin 290)) d270_0 i
  have d271_0 : ∀ i : Fin 16384, (left.states 271).mem "parameter0" i.val=(right.states 62).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 271 i.val (by decide),
      candidate_parameter0_before M initial right 62 i.val (by decide)]
  have v271 : ∀ i : Fin 512, (left.states 272).mem "vmul_60" i.val=(right.states 63).mem "candidate_vmul_30" i.val := by
    intro i
    exact pair271_same_run M (left.states 271) (right.states 62) (left.states 272) (right.states 63)
      (left.step (271 : Fin 290)) (right.step (62 : Fin 290)) d271_0 i
  have d272_0 : ∀ i : Fin 512, (left.states 272).mem "vto_copy_30" i.val=(right.states 94).mem "candidate_vto_copy_30" i.val := by
    intro i
    have lf := original_read M initial left (270 : Fin 290) 272 i.val (by decide) (by decide)
    change (left.states 272).mem "vto_copy_30" i.val=(left.states 271).mem "vto_copy_30" i.val at lf
    have rf := candidate_read M initial right (30 : Fin 290) 94 i.val (by decide) (by decide)
    change (right.states 94).mem "candidate_vto_copy_30" i.val=(right.states 31).mem "candidate_vto_copy_30" i.val at rf
    exact lf.trans ((v270 i).trans rf.symm)
  have v272 : ∀ i : Fin 512, (left.states 273).mem "vlerp_30" i.val=(right.states 95).mem "candidate_vlerp_30" i.val := by
    intro i
    exact pair272_same_run M (left.states 272) (right.states 94) (left.states 273) (right.states 95)
      (left.step (272 : Fin 290)) (right.step (94 : Fin 290)) d272_0 i
  have v273 : ∀ i : Fin 512, (left.states 274).mem "vmul_61" i.val=(right.states 127).mem "candidate_vmul_62" i.val := by
    intro i
    exact pair273_same_run M (left.states 273) (right.states 126) (left.states 274) (right.states 127)
      (left.step (273 : Fin 290)) (right.step (126 : Fin 290))  i
  have d274_0 : ∀ i : Fin 512, (left.states 274).mem "vmul_61" i.val=(right.states 158).mem "candidate_vmul_62" i.val := by
    intro i
    have lf := original_read M initial left (273 : Fin 290) 274 i.val (by decide) (by decide)
    change (left.states 274).mem "vmul_61" i.val=(left.states 274).mem "vmul_61" i.val at lf
    have rf := candidate_read M initial right (126 : Fin 290) 158 i.val (by decide) (by decide)
    change (right.states 158).mem "candidate_vmul_62" i.val=(right.states 127).mem "candidate_vmul_62" i.val at rf
    exact lf.trans ((v273 i).trans rf.symm)
  have d274_1 : ∀ i : Fin 512, (left.states 274).mem "vto_copy_30" i.val=(right.states 158).mem "candidate_vto_copy_30" i.val := by
    intro i
    have lf := original_read M initial left (270 : Fin 290) 274 i.val (by decide) (by decide)
    change (left.states 274).mem "vto_copy_30" i.val=(left.states 271).mem "vto_copy_30" i.val at lf
    have rf := candidate_read M initial right (30 : Fin 290) 158 i.val (by decide) (by decide)
    change (right.states 158).mem "candidate_vto_copy_30" i.val=(right.states 31).mem "candidate_vto_copy_30" i.val at rf
    exact lf.trans ((v270 i).trans rf.symm)
  have v274 : ∀ i : Fin 512, (left.states 275).mem "vaddcmul_30" i.val=(right.states 159).mem "candidate_vaddcmul_30" i.val := by
    intro i
    exact pair274_same_run M (left.states 274) (right.states 158) (left.states 275) (right.states 159)
      (left.step (274 : Fin 290)) (right.step (158 : Fin 290)) d274_0 d274_1 i
  have d275_0 : ∀ i : Fin 512, (left.states 275).mem "vaddcmul_30" i.val=(right.states 190).mem "candidate_vaddcmul_30" i.val := by
    intro i
    have lf := original_read M initial left (274 : Fin 290) 275 i.val (by decide) (by decide)
    change (left.states 275).mem "vaddcmul_30" i.val=(left.states 275).mem "vaddcmul_30" i.val at lf
    have rf := candidate_read M initial right (158 : Fin 290) 190 i.val (by decide) (by decide)
    change (right.states 190).mem "candidate_vaddcmul_30" i.val=(right.states 159).mem "candidate_vaddcmul_30" i.val at rf
    exact lf.trans ((v274 i).trans rf.symm)
  have v275 : ∀ i : Fin 512, (left.states 276).mem "vsqrt_30" i.val=(right.states 191).mem "candidate_vsqrt_30" i.val := by
    intro i
    exact pair275_same_run M (left.states 275) (right.states 190) (left.states 276) (right.states 191)
      (left.step (275 : Fin 290)) (right.step (190 : Fin 290)) d275_0 i
  have d276_0 : ∀ i : Fin 512, (left.states 276).mem "vsqrt_30" i.val=(right.states 222).mem "candidate_vsqrt_30" i.val := by
    intro i
    have lf := original_read M initial left (275 : Fin 290) 276 i.val (by decide) (by decide)
    change (left.states 276).mem "vsqrt_30" i.val=(left.states 276).mem "vsqrt_30" i.val at lf
    have rf := candidate_read M initial right (190 : Fin 290) 222 i.val (by decide) (by decide)
    change (right.states 222).mem "candidate_vsqrt_30" i.val=(right.states 191).mem "candidate_vsqrt_30" i.val at rf
    exact lf.trans ((v275 i).trans rf.symm)
  have v276 : ∀ i : Fin 512, (left.states 277).mem "vdiv_30" i.val=(right.states 223).mem "candidate_vdiv_30" i.val := by
    intro i
    exact pair276_same_run M (left.states 276) (right.states 222) (left.states 277) (right.states 223)
      (left.step (276 : Fin 290)) (right.step (222 : Fin 290)) d276_0 i
  have d277_0 : ∀ i : Fin 512, (left.states 277).mem "vdiv_30" i.val=(right.states 254).mem "candidate_vdiv_30" i.val := by
    intro i
    have lf := original_read M initial left (276 : Fin 290) 277 i.val (by decide) (by decide)
    change (left.states 277).mem "vdiv_30" i.val=(left.states 277).mem "vdiv_30" i.val at lf
    have rf := candidate_read M initial right (222 : Fin 290) 254 i.val (by decide) (by decide)
    change (right.states 254).mem "candidate_vdiv_30" i.val=(right.states 223).mem "candidate_vdiv_30" i.val at rf
    exact lf.trans ((v276 i).trans rf.symm)
  have v277 : ∀ i : Fin 512, (left.states 278).mem "vadd_30" i.val=(right.states 255).mem "candidate_vadd_30" i.val := by
    intro i
    exact pair277_same_run M (left.states 277) (right.states 254) (left.states 278) (right.states 255)
      (left.step (277 : Fin 290)) (right.step (254 : Fin 290)) d277_0 i
  have d278_0 : ∀ i : Fin 512, (left.states 278).mem "vmul_60" i.val=(right.states 286).mem "candidate_vmul_30" i.val := by
    intro i
    have lf := original_read M initial left (271 : Fin 290) 278 i.val (by decide) (by decide)
    change (left.states 278).mem "vmul_60" i.val=(left.states 272).mem "vmul_60" i.val at lf
    have rf := candidate_read M initial right (62 : Fin 290) 286 i.val (by decide) (by decide)
    change (right.states 286).mem "candidate_vmul_30" i.val=(right.states 63).mem "candidate_vmul_30" i.val at rf
    exact lf.trans ((v271 i).trans rf.symm)
  have d278_1 : ∀ i : Fin 512, (left.states 278).mem "vlerp_30" i.val=(right.states 286).mem "candidate_vlerp_30" i.val := by
    intro i
    have lf := original_read M initial left (272 : Fin 290) 278 i.val (by decide) (by decide)
    change (left.states 278).mem "vlerp_30" i.val=(left.states 273).mem "vlerp_30" i.val at lf
    have rf := candidate_read M initial right (94 : Fin 290) 286 i.val (by decide) (by decide)
    change (right.states 286).mem "candidate_vlerp_30" i.val=(right.states 95).mem "candidate_vlerp_30" i.val at rf
    exact lf.trans ((v272 i).trans rf.symm)
  have d278_2 : ∀ i : Fin 512, (left.states 278).mem "vadd_30" i.val=(right.states 286).mem "candidate_vadd_30" i.val := by
    intro i
    have lf := original_read M initial left (277 : Fin 290) 278 i.val (by decide) (by decide)
    change (left.states 278).mem "vadd_30" i.val=(left.states 278).mem "vadd_30" i.val at lf
    have rf := candidate_read M initial right (254 : Fin 290) 286 i.val (by decide) (by decide)
    change (right.states 286).mem "candidate_vadd_30" i.val=(right.states 255).mem "candidate_vadd_30" i.val at rf
    exact lf.trans ((v277 i).trans rf.symm)
  have v278 : ∀ i : Fin 512, (left.states 279).mem "vaddcdiv_30" i.val=(right.states 287).mem "candidate_vaddcdiv_30" i.val := by
    intro i
    exact pair278_same_run M (left.states 278) (right.states 286) (left.states 279) (right.states 287)
      (left.step (278 : Fin 290)) (right.step (286 : Fin 290)) d278_0 d278_1 d278_2 i
  have d279_0 : ∀ i : Fin 16384, (left.states 279).mem "input0" i.val=(right.states 31).mem "input0" i.val := by
    intro i
    rw [original_input0_before M initial left 279 i.val (by decide),
      candidate_input0_before M initial right 31 i.val (by decide)]
  have v279 : ∀ i : Fin 512, (left.states 280).mem "vto_copy_31" i.val=(right.states 32).mem "candidate_vto_copy_31" i.val := by
    intro i
    exact pair279_same_run M (left.states 279) (right.states 31) (left.states 280) (right.states 32)
      (left.step (279 : Fin 290)) (right.step (31 : Fin 290)) d279_0 i
  have d280_0 : ∀ i : Fin 16384, (left.states 280).mem "parameter0" i.val=(right.states 63).mem "parameter0" i.val := by
    intro i
    rw [original_parameter0_before M initial left 280 i.val (by decide),
      candidate_parameter0_before M initial right 63 i.val (by decide)]
  have v280 : ∀ i : Fin 512, (left.states 281).mem "vmul_62" i.val=(right.states 64).mem "candidate_vmul_31" i.val := by
    intro i
    exact pair280_same_run M (left.states 280) (right.states 63) (left.states 281) (right.states 64)
      (left.step (280 : Fin 290)) (right.step (63 : Fin 290)) d280_0 i
  have d281_0 : ∀ i : Fin 512, (left.states 281).mem "vto_copy_31" i.val=(right.states 95).mem "candidate_vto_copy_31" i.val := by
    intro i
    have lf := original_read M initial left (279 : Fin 290) 281 i.val (by decide) (by decide)
    change (left.states 281).mem "vto_copy_31" i.val=(left.states 280).mem "vto_copy_31" i.val at lf
    have rf := candidate_read M initial right (31 : Fin 290) 95 i.val (by decide) (by decide)
    change (right.states 95).mem "candidate_vto_copy_31" i.val=(right.states 32).mem "candidate_vto_copy_31" i.val at rf
    exact lf.trans ((v279 i).trans rf.symm)
  have v281 : ∀ i : Fin 512, (left.states 282).mem "vlerp_31" i.val=(right.states 96).mem "candidate_vlerp_31" i.val := by
    intro i
    exact pair281_same_run M (left.states 281) (right.states 95) (left.states 282) (right.states 96)
      (left.step (281 : Fin 290)) (right.step (95 : Fin 290)) d281_0 i
  have v282 : ∀ i : Fin 512, (left.states 283).mem "vmul_63" i.val=(right.states 128).mem "candidate_vmul_63" i.val := by
    intro i
    exact pair282_same_run M (left.states 282) (right.states 127) (left.states 283) (right.states 128)
      (left.step (282 : Fin 290)) (right.step (127 : Fin 290))  i
  have d283_0 : ∀ i : Fin 512, (left.states 283).mem "vmul_63" i.val=(right.states 159).mem "candidate_vmul_63" i.val := by
    intro i
    have lf := original_read M initial left (282 : Fin 290) 283 i.val (by decide) (by decide)
    change (left.states 283).mem "vmul_63" i.val=(left.states 283).mem "vmul_63" i.val at lf
    have rf := candidate_read M initial right (127 : Fin 290) 159 i.val (by decide) (by decide)
    change (right.states 159).mem "candidate_vmul_63" i.val=(right.states 128).mem "candidate_vmul_63" i.val at rf
    exact lf.trans ((v282 i).trans rf.symm)
  have d283_1 : ∀ i : Fin 512, (left.states 283).mem "vto_copy_31" i.val=(right.states 159).mem "candidate_vto_copy_31" i.val := by
    intro i
    have lf := original_read M initial left (279 : Fin 290) 283 i.val (by decide) (by decide)
    change (left.states 283).mem "vto_copy_31" i.val=(left.states 280).mem "vto_copy_31" i.val at lf
    have rf := candidate_read M initial right (31 : Fin 290) 159 i.val (by decide) (by decide)
    change (right.states 159).mem "candidate_vto_copy_31" i.val=(right.states 32).mem "candidate_vto_copy_31" i.val at rf
    exact lf.trans ((v279 i).trans rf.symm)
  have v283 : ∀ i : Fin 512, (left.states 284).mem "vaddcmul_31" i.val=(right.states 160).mem "candidate_vaddcmul_31" i.val := by
    intro i
    exact pair283_same_run M (left.states 283) (right.states 159) (left.states 284) (right.states 160)
      (left.step (283 : Fin 290)) (right.step (159 : Fin 290)) d283_0 d283_1 i
  have d284_0 : ∀ i : Fin 512, (left.states 284).mem "vaddcmul_31" i.val=(right.states 191).mem "candidate_vaddcmul_31" i.val := by
    intro i
    have lf := original_read M initial left (283 : Fin 290) 284 i.val (by decide) (by decide)
    change (left.states 284).mem "vaddcmul_31" i.val=(left.states 284).mem "vaddcmul_31" i.val at lf
    have rf := candidate_read M initial right (159 : Fin 290) 191 i.val (by decide) (by decide)
    change (right.states 191).mem "candidate_vaddcmul_31" i.val=(right.states 160).mem "candidate_vaddcmul_31" i.val at rf
    exact lf.trans ((v283 i).trans rf.symm)
  have v284 : ∀ i : Fin 512, (left.states 285).mem "vsqrt_31" i.val=(right.states 192).mem "candidate_vsqrt_31" i.val := by
    intro i
    exact pair284_same_run M (left.states 284) (right.states 191) (left.states 285) (right.states 192)
      (left.step (284 : Fin 290)) (right.step (191 : Fin 290)) d284_0 i
  have d285_0 : ∀ i : Fin 512, (left.states 285).mem "vsqrt_31" i.val=(right.states 223).mem "candidate_vsqrt_31" i.val := by
    intro i
    have lf := original_read M initial left (284 : Fin 290) 285 i.val (by decide) (by decide)
    change (left.states 285).mem "vsqrt_31" i.val=(left.states 285).mem "vsqrt_31" i.val at lf
    have rf := candidate_read M initial right (191 : Fin 290) 223 i.val (by decide) (by decide)
    change (right.states 223).mem "candidate_vsqrt_31" i.val=(right.states 192).mem "candidate_vsqrt_31" i.val at rf
    exact lf.trans ((v284 i).trans rf.symm)
  have v285 : ∀ i : Fin 512, (left.states 286).mem "vdiv_31" i.val=(right.states 224).mem "candidate_vdiv_31" i.val := by
    intro i
    exact pair285_same_run M (left.states 285) (right.states 223) (left.states 286) (right.states 224)
      (left.step (285 : Fin 290)) (right.step (223 : Fin 290)) d285_0 i
  have d286_0 : ∀ i : Fin 512, (left.states 286).mem "vdiv_31" i.val=(right.states 255).mem "candidate_vdiv_31" i.val := by
    intro i
    have lf := original_read M initial left (285 : Fin 290) 286 i.val (by decide) (by decide)
    change (left.states 286).mem "vdiv_31" i.val=(left.states 286).mem "vdiv_31" i.val at lf
    have rf := candidate_read M initial right (223 : Fin 290) 255 i.val (by decide) (by decide)
    change (right.states 255).mem "candidate_vdiv_31" i.val=(right.states 224).mem "candidate_vdiv_31" i.val at rf
    exact lf.trans ((v285 i).trans rf.symm)
  have v286 : ∀ i : Fin 512, (left.states 287).mem "vadd_31" i.val=(right.states 256).mem "candidate_vadd_31" i.val := by
    intro i
    exact pair286_same_run M (left.states 286) (right.states 255) (left.states 287) (right.states 256)
      (left.step (286 : Fin 290)) (right.step (255 : Fin 290)) d286_0 i
  have d287_0 : ∀ i : Fin 512, (left.states 287).mem "vmul_62" i.val=(right.states 287).mem "candidate_vmul_31" i.val := by
    intro i
    have lf := original_read M initial left (280 : Fin 290) 287 i.val (by decide) (by decide)
    change (left.states 287).mem "vmul_62" i.val=(left.states 281).mem "vmul_62" i.val at lf
    have rf := candidate_read M initial right (63 : Fin 290) 287 i.val (by decide) (by decide)
    change (right.states 287).mem "candidate_vmul_31" i.val=(right.states 64).mem "candidate_vmul_31" i.val at rf
    exact lf.trans ((v280 i).trans rf.symm)
  have d287_1 : ∀ i : Fin 512, (left.states 287).mem "vlerp_31" i.val=(right.states 287).mem "candidate_vlerp_31" i.val := by
    intro i
    have lf := original_read M initial left (281 : Fin 290) 287 i.val (by decide) (by decide)
    change (left.states 287).mem "vlerp_31" i.val=(left.states 282).mem "vlerp_31" i.val at lf
    have rf := candidate_read M initial right (95 : Fin 290) 287 i.val (by decide) (by decide)
    change (right.states 287).mem "candidate_vlerp_31" i.val=(right.states 96).mem "candidate_vlerp_31" i.val at rf
    exact lf.trans ((v281 i).trans rf.symm)
  have d287_2 : ∀ i : Fin 512, (left.states 287).mem "vadd_31" i.val=(right.states 287).mem "candidate_vadd_31" i.val := by
    intro i
    have lf := original_read M initial left (286 : Fin 290) 287 i.val (by decide) (by decide)
    change (left.states 287).mem "vadd_31" i.val=(left.states 287).mem "vadd_31" i.val at lf
    have rf := candidate_read M initial right (255 : Fin 290) 287 i.val (by decide) (by decide)
    change (right.states 287).mem "candidate_vadd_31" i.val=(right.states 256).mem "candidate_vadd_31" i.val at rf
    exact lf.trans ((v286 i).trans rf.symm)
  have v287 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_31" i.val=(right.states 288).mem "candidate_vaddcdiv_31" i.val := by
    intro i
    exact pair287_same_run M (left.states 287) (right.states 287) (left.states 288) (right.states 288)
      (left.step (287 : Fin 290)) (right.step (287 : Fin 290)) d287_0 d287_1 d287_2 i
  have d288_0 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv" i.val=(right.states 288).mem "candidate_vaddcdiv" i.val := by
    intro i
    have lf := original_read M initial left (8 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv" i.val=(left.states 9).mem "vaddcdiv" i.val at lf
    have rf := candidate_read M initial right (256 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv" i.val=(right.states 257).mem "candidate_vaddcdiv" i.val at rf
    exact lf.trans ((v8 i).trans rf.symm)
  have d288_1 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_1" i.val=(right.states 288).mem "candidate_vaddcdiv_1" i.val := by
    intro i
    have lf := original_read M initial left (17 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_1" i.val=(left.states 18).mem "vaddcdiv_1" i.val at lf
    have rf := candidate_read M initial right (257 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_1" i.val=(right.states 258).mem "candidate_vaddcdiv_1" i.val at rf
    exact lf.trans ((v17 i).trans rf.symm)
  have d288_2 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_2" i.val=(right.states 288).mem "candidate_vaddcdiv_2" i.val := by
    intro i
    have lf := original_read M initial left (26 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_2" i.val=(left.states 27).mem "vaddcdiv_2" i.val at lf
    have rf := candidate_read M initial right (258 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_2" i.val=(right.states 259).mem "candidate_vaddcdiv_2" i.val at rf
    exact lf.trans ((v26 i).trans rf.symm)
  have d288_3 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_3" i.val=(right.states 288).mem "candidate_vaddcdiv_3" i.val := by
    intro i
    have lf := original_read M initial left (35 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_3" i.val=(left.states 36).mem "vaddcdiv_3" i.val at lf
    have rf := candidate_read M initial right (259 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_3" i.val=(right.states 260).mem "candidate_vaddcdiv_3" i.val at rf
    exact lf.trans ((v35 i).trans rf.symm)
  have d288_4 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_4" i.val=(right.states 288).mem "candidate_vaddcdiv_4" i.val := by
    intro i
    have lf := original_read M initial left (44 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_4" i.val=(left.states 45).mem "vaddcdiv_4" i.val at lf
    have rf := candidate_read M initial right (260 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_4" i.val=(right.states 261).mem "candidate_vaddcdiv_4" i.val at rf
    exact lf.trans ((v44 i).trans rf.symm)
  have d288_5 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_5" i.val=(right.states 288).mem "candidate_vaddcdiv_5" i.val := by
    intro i
    have lf := original_read M initial left (53 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_5" i.val=(left.states 54).mem "vaddcdiv_5" i.val at lf
    have rf := candidate_read M initial right (261 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_5" i.val=(right.states 262).mem "candidate_vaddcdiv_5" i.val at rf
    exact lf.trans ((v53 i).trans rf.symm)
  have d288_6 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_6" i.val=(right.states 288).mem "candidate_vaddcdiv_6" i.val := by
    intro i
    have lf := original_read M initial left (62 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_6" i.val=(left.states 63).mem "vaddcdiv_6" i.val at lf
    have rf := candidate_read M initial right (262 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_6" i.val=(right.states 263).mem "candidate_vaddcdiv_6" i.val at rf
    exact lf.trans ((v62 i).trans rf.symm)
  have d288_7 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_7" i.val=(right.states 288).mem "candidate_vaddcdiv_7" i.val := by
    intro i
    have lf := original_read M initial left (71 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_7" i.val=(left.states 72).mem "vaddcdiv_7" i.val at lf
    have rf := candidate_read M initial right (263 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_7" i.val=(right.states 264).mem "candidate_vaddcdiv_7" i.val at rf
    exact lf.trans ((v71 i).trans rf.symm)
  have d288_8 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_8" i.val=(right.states 288).mem "candidate_vaddcdiv_8" i.val := by
    intro i
    have lf := original_read M initial left (80 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_8" i.val=(left.states 81).mem "vaddcdiv_8" i.val at lf
    have rf := candidate_read M initial right (264 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_8" i.val=(right.states 265).mem "candidate_vaddcdiv_8" i.val at rf
    exact lf.trans ((v80 i).trans rf.symm)
  have d288_9 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_9" i.val=(right.states 288).mem "candidate_vaddcdiv_9" i.val := by
    intro i
    have lf := original_read M initial left (89 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_9" i.val=(left.states 90).mem "vaddcdiv_9" i.val at lf
    have rf := candidate_read M initial right (265 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_9" i.val=(right.states 266).mem "candidate_vaddcdiv_9" i.val at rf
    exact lf.trans ((v89 i).trans rf.symm)
  have d288_10 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_10" i.val=(right.states 288).mem "candidate_vaddcdiv_10" i.val := by
    intro i
    have lf := original_read M initial left (98 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_10" i.val=(left.states 99).mem "vaddcdiv_10" i.val at lf
    have rf := candidate_read M initial right (266 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_10" i.val=(right.states 267).mem "candidate_vaddcdiv_10" i.val at rf
    exact lf.trans ((v98 i).trans rf.symm)
  have d288_11 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_11" i.val=(right.states 288).mem "candidate_vaddcdiv_11" i.val := by
    intro i
    have lf := original_read M initial left (107 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_11" i.val=(left.states 108).mem "vaddcdiv_11" i.val at lf
    have rf := candidate_read M initial right (267 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_11" i.val=(right.states 268).mem "candidate_vaddcdiv_11" i.val at rf
    exact lf.trans ((v107 i).trans rf.symm)
  have d288_12 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_12" i.val=(right.states 288).mem "candidate_vaddcdiv_12" i.val := by
    intro i
    have lf := original_read M initial left (116 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_12" i.val=(left.states 117).mem "vaddcdiv_12" i.val at lf
    have rf := candidate_read M initial right (268 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_12" i.val=(right.states 269).mem "candidate_vaddcdiv_12" i.val at rf
    exact lf.trans ((v116 i).trans rf.symm)
  have d288_13 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_13" i.val=(right.states 288).mem "candidate_vaddcdiv_13" i.val := by
    intro i
    have lf := original_read M initial left (125 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_13" i.val=(left.states 126).mem "vaddcdiv_13" i.val at lf
    have rf := candidate_read M initial right (269 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_13" i.val=(right.states 270).mem "candidate_vaddcdiv_13" i.val at rf
    exact lf.trans ((v125 i).trans rf.symm)
  have d288_14 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_14" i.val=(right.states 288).mem "candidate_vaddcdiv_14" i.val := by
    intro i
    have lf := original_read M initial left (134 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_14" i.val=(left.states 135).mem "vaddcdiv_14" i.val at lf
    have rf := candidate_read M initial right (270 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_14" i.val=(right.states 271).mem "candidate_vaddcdiv_14" i.val at rf
    exact lf.trans ((v134 i).trans rf.symm)
  have d288_15 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_15" i.val=(right.states 288).mem "candidate_vaddcdiv_15" i.val := by
    intro i
    have lf := original_read M initial left (143 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_15" i.val=(left.states 144).mem "vaddcdiv_15" i.val at lf
    have rf := candidate_read M initial right (271 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_15" i.val=(right.states 272).mem "candidate_vaddcdiv_15" i.val at rf
    exact lf.trans ((v143 i).trans rf.symm)
  have d288_16 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_16" i.val=(right.states 288).mem "candidate_vaddcdiv_16" i.val := by
    intro i
    have lf := original_read M initial left (152 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_16" i.val=(left.states 153).mem "vaddcdiv_16" i.val at lf
    have rf := candidate_read M initial right (272 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_16" i.val=(right.states 273).mem "candidate_vaddcdiv_16" i.val at rf
    exact lf.trans ((v152 i).trans rf.symm)
  have d288_17 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_17" i.val=(right.states 288).mem "candidate_vaddcdiv_17" i.val := by
    intro i
    have lf := original_read M initial left (161 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_17" i.val=(left.states 162).mem "vaddcdiv_17" i.val at lf
    have rf := candidate_read M initial right (273 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_17" i.val=(right.states 274).mem "candidate_vaddcdiv_17" i.val at rf
    exact lf.trans ((v161 i).trans rf.symm)
  have d288_18 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_18" i.val=(right.states 288).mem "candidate_vaddcdiv_18" i.val := by
    intro i
    have lf := original_read M initial left (170 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_18" i.val=(left.states 171).mem "vaddcdiv_18" i.val at lf
    have rf := candidate_read M initial right (274 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_18" i.val=(right.states 275).mem "candidate_vaddcdiv_18" i.val at rf
    exact lf.trans ((v170 i).trans rf.symm)
  have d288_19 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_19" i.val=(right.states 288).mem "candidate_vaddcdiv_19" i.val := by
    intro i
    have lf := original_read M initial left (179 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_19" i.val=(left.states 180).mem "vaddcdiv_19" i.val at lf
    have rf := candidate_read M initial right (275 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_19" i.val=(right.states 276).mem "candidate_vaddcdiv_19" i.val at rf
    exact lf.trans ((v179 i).trans rf.symm)
  have d288_20 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_20" i.val=(right.states 288).mem "candidate_vaddcdiv_20" i.val := by
    intro i
    have lf := original_read M initial left (188 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_20" i.val=(left.states 189).mem "vaddcdiv_20" i.val at lf
    have rf := candidate_read M initial right (276 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_20" i.val=(right.states 277).mem "candidate_vaddcdiv_20" i.val at rf
    exact lf.trans ((v188 i).trans rf.symm)
  have d288_21 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_21" i.val=(right.states 288).mem "candidate_vaddcdiv_21" i.val := by
    intro i
    have lf := original_read M initial left (197 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_21" i.val=(left.states 198).mem "vaddcdiv_21" i.val at lf
    have rf := candidate_read M initial right (277 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_21" i.val=(right.states 278).mem "candidate_vaddcdiv_21" i.val at rf
    exact lf.trans ((v197 i).trans rf.symm)
  have d288_22 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_22" i.val=(right.states 288).mem "candidate_vaddcdiv_22" i.val := by
    intro i
    have lf := original_read M initial left (206 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_22" i.val=(left.states 207).mem "vaddcdiv_22" i.val at lf
    have rf := candidate_read M initial right (278 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_22" i.val=(right.states 279).mem "candidate_vaddcdiv_22" i.val at rf
    exact lf.trans ((v206 i).trans rf.symm)
  have d288_23 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_23" i.val=(right.states 288).mem "candidate_vaddcdiv_23" i.val := by
    intro i
    have lf := original_read M initial left (215 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_23" i.val=(left.states 216).mem "vaddcdiv_23" i.val at lf
    have rf := candidate_read M initial right (279 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_23" i.val=(right.states 280).mem "candidate_vaddcdiv_23" i.val at rf
    exact lf.trans ((v215 i).trans rf.symm)
  have d288_24 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_24" i.val=(right.states 288).mem "candidate_vaddcdiv_24" i.val := by
    intro i
    have lf := original_read M initial left (224 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_24" i.val=(left.states 225).mem "vaddcdiv_24" i.val at lf
    have rf := candidate_read M initial right (280 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_24" i.val=(right.states 281).mem "candidate_vaddcdiv_24" i.val at rf
    exact lf.trans ((v224 i).trans rf.symm)
  have d288_25 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_25" i.val=(right.states 288).mem "candidate_vaddcdiv_25" i.val := by
    intro i
    have lf := original_read M initial left (233 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_25" i.val=(left.states 234).mem "vaddcdiv_25" i.val at lf
    have rf := candidate_read M initial right (281 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_25" i.val=(right.states 282).mem "candidate_vaddcdiv_25" i.val at rf
    exact lf.trans ((v233 i).trans rf.symm)
  have d288_26 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_26" i.val=(right.states 288).mem "candidate_vaddcdiv_26" i.val := by
    intro i
    have lf := original_read M initial left (242 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_26" i.val=(left.states 243).mem "vaddcdiv_26" i.val at lf
    have rf := candidate_read M initial right (282 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_26" i.val=(right.states 283).mem "candidate_vaddcdiv_26" i.val at rf
    exact lf.trans ((v242 i).trans rf.symm)
  have d288_27 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_27" i.val=(right.states 288).mem "candidate_vaddcdiv_27" i.val := by
    intro i
    have lf := original_read M initial left (251 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_27" i.val=(left.states 252).mem "vaddcdiv_27" i.val at lf
    have rf := candidate_read M initial right (283 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_27" i.val=(right.states 284).mem "candidate_vaddcdiv_27" i.val at rf
    exact lf.trans ((v251 i).trans rf.symm)
  have d288_28 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_28" i.val=(right.states 288).mem "candidate_vaddcdiv_28" i.val := by
    intro i
    have lf := original_read M initial left (260 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_28" i.val=(left.states 261).mem "vaddcdiv_28" i.val at lf
    have rf := candidate_read M initial right (284 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_28" i.val=(right.states 285).mem "candidate_vaddcdiv_28" i.val at rf
    exact lf.trans ((v260 i).trans rf.symm)
  have d288_29 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_29" i.val=(right.states 288).mem "candidate_vaddcdiv_29" i.val := by
    intro i
    have lf := original_read M initial left (269 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_29" i.val=(left.states 270).mem "vaddcdiv_29" i.val at lf
    have rf := candidate_read M initial right (285 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_29" i.val=(right.states 286).mem "candidate_vaddcdiv_29" i.val at rf
    exact lf.trans ((v269 i).trans rf.symm)
  have d288_30 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_30" i.val=(right.states 288).mem "candidate_vaddcdiv_30" i.val := by
    intro i
    have lf := original_read M initial left (278 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_30" i.val=(left.states 279).mem "vaddcdiv_30" i.val at lf
    have rf := candidate_read M initial right (286 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_30" i.val=(right.states 287).mem "candidate_vaddcdiv_30" i.val at rf
    exact lf.trans ((v278 i).trans rf.symm)
  have d288_31 : ∀ i : Fin 512, (left.states 288).mem "vaddcdiv_31" i.val=(right.states 288).mem "candidate_vaddcdiv_31" i.val := by
    intro i
    have lf := original_read M initial left (287 : Fin 290) 288 i.val (by decide) (by decide)
    change (left.states 288).mem "vaddcdiv_31" i.val=(left.states 288).mem "vaddcdiv_31" i.val at lf
    have rf := candidate_read M initial right (287 : Fin 290) 288 i.val (by decide) (by decide)
    change (right.states 288).mem "candidate_vaddcdiv_31" i.val=(right.states 288).mem "candidate_vaddcdiv_31" i.val at rf
    exact lf.trans ((v287 i).trans rf.symm)
  have v288 : ∀ i : Fin 16384, (left.states 289).mem "vstack" i.val=(right.states 289).mem "candidate_vstack" i.val := by
    intro i
    exact pair288_same_run M (left.states 288) (right.states 288) (left.states 289) (right.states 289)
      (left.step (288 : Fin 290)) (right.step (288 : Fin 290)) d288_0 d288_1 d288_2 d288_3 d288_4 d288_5 d288_6 d288_7 d288_8 d288_9 d288_10 d288_11 d288_12 d288_13 d288_14 d288_15 d288_16 d288_17 d288_18 d288_19 d288_20 d288_21 d288_22 d288_23 d288_24 d288_25 d288_26 d288_27 d288_28 d288_29 d288_30 d288_31 i
  have d289_0 : ∀ i : Fin 16384, (left.states 289).mem "vstack" i.val=(right.states 289).mem "candidate_vstack" i.val := by
    intro i
    have lf := original_read M initial left (288 : Fin 290) 289 i.val (by decide) (by decide)
    change (left.states 289).mem "vstack" i.val=(left.states 289).mem "vstack" i.val at lf
    have rf := candidate_read M initial right (288 : Fin 290) 289 i.val (by decide) (by decide)
    change (right.states 289).mem "candidate_vstack" i.val=(right.states 289).mem "candidate_vstack" i.val at rf
    exact lf.trans ((v288 i).trans rf.symm)
  have v289 : ∀ i : Fin 16384, (left.states 290).mem "out" i.val=(right.states 290).mem "out" i.val := by
    intro i
    exact pair289_same_run M (left.states 289) (right.states 289) (left.states 290) (right.states 290)
      (left.step (289 : Fin 290)) (right.step (289 : Fin 290)) d289_0 i
  exact v289 i
#axiomsClean outputs_equal

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
