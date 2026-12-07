import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.DistinctRegions
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Frames
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Traces
import bench.support.FP.PortTable
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def candidateDests : List RegionName := ["candidate_vto_copy","candidate_vto_copy_1","candidate_vto_copy_2","candidate_vto_copy_3","candidate_vto_copy_4","candidate_vto_copy_5","candidate_vto_copy_6","candidate_vto_copy_7","candidate_vto_copy_8","candidate_vto_copy_9","candidate_vto_copy_10","candidate_vto_copy_11","candidate_vto_copy_12","candidate_vto_copy_13","candidate_vto_copy_14","candidate_vto_copy_15","candidate_vto_copy_16","candidate_vto_copy_17","candidate_vto_copy_18","candidate_vto_copy_19","candidate_vto_copy_20","candidate_vto_copy_21","candidate_vto_copy_22","candidate_vto_copy_23","candidate_vto_copy_24","candidate_vto_copy_25","candidate_vto_copy_26","candidate_vto_copy_27","candidate_vto_copy_28","candidate_vto_copy_29","candidate_vto_copy_30","candidate_vto_copy_31","candidate_vmul","candidate_vmul_1","candidate_vmul_2","candidate_vmul_3","candidate_vmul_4","candidate_vmul_5","candidate_vmul_6","candidate_vmul_7","candidate_vmul_8","candidate_vmul_9","candidate_vmul_10","candidate_vmul_11","candidate_vmul_12","candidate_vmul_13","candidate_vmul_14","candidate_vmul_15","candidate_vmul_16","candidate_vmul_17","candidate_vmul_18","candidate_vmul_19","candidate_vmul_20","candidate_vmul_21","candidate_vmul_22","candidate_vmul_23","candidate_vmul_24","candidate_vmul_25","candidate_vmul_26","candidate_vmul_27","candidate_vmul_28","candidate_vmul_29","candidate_vmul_30","candidate_vmul_31","candidate_vlerp","candidate_vlerp_1","candidate_vlerp_2","candidate_vlerp_3","candidate_vlerp_4","candidate_vlerp_5","candidate_vlerp_6","candidate_vlerp_7","candidate_vlerp_8","candidate_vlerp_9","candidate_vlerp_10","candidate_vlerp_11","candidate_vlerp_12","candidate_vlerp_13","candidate_vlerp_14","candidate_vlerp_15","candidate_vlerp_16","candidate_vlerp_17","candidate_vlerp_18","candidate_vlerp_19","candidate_vlerp_20","candidate_vlerp_21","candidate_vlerp_22","candidate_vlerp_23","candidate_vlerp_24","candidate_vlerp_25","candidate_vlerp_26","candidate_vlerp_27","candidate_vlerp_28","candidate_vlerp_29","candidate_vlerp_30","candidate_vlerp_31","candidate_vmul_32","candidate_vmul_33","candidate_vmul_34","candidate_vmul_35","candidate_vmul_36","candidate_vmul_37","candidate_vmul_38","candidate_vmul_39","candidate_vmul_40","candidate_vmul_41","candidate_vmul_42","candidate_vmul_43","candidate_vmul_44","candidate_vmul_45","candidate_vmul_46","candidate_vmul_47","candidate_vmul_48","candidate_vmul_49","candidate_vmul_50","candidate_vmul_51","candidate_vmul_52","candidate_vmul_53","candidate_vmul_54","candidate_vmul_55","candidate_vmul_56","candidate_vmul_57","candidate_vmul_58","candidate_vmul_59","candidate_vmul_60","candidate_vmul_61","candidate_vmul_62","candidate_vmul_63","candidate_vaddcmul","candidate_vaddcmul_1","candidate_vaddcmul_2","candidate_vaddcmul_3","candidate_vaddcmul_4","candidate_vaddcmul_5","candidate_vaddcmul_6","candidate_vaddcmul_7","candidate_vaddcmul_8","candidate_vaddcmul_9","candidate_vaddcmul_10","candidate_vaddcmul_11","candidate_vaddcmul_12","candidate_vaddcmul_13","candidate_vaddcmul_14","candidate_vaddcmul_15","candidate_vaddcmul_16","candidate_vaddcmul_17","candidate_vaddcmul_18","candidate_vaddcmul_19","candidate_vaddcmul_20","candidate_vaddcmul_21","candidate_vaddcmul_22","candidate_vaddcmul_23","candidate_vaddcmul_24","candidate_vaddcmul_25","candidate_vaddcmul_26","candidate_vaddcmul_27","candidate_vaddcmul_28","candidate_vaddcmul_29","candidate_vaddcmul_30","candidate_vaddcmul_31","candidate_vsqrt","candidate_vsqrt_1","candidate_vsqrt_2","candidate_vsqrt_3","candidate_vsqrt_4","candidate_vsqrt_5","candidate_vsqrt_6","candidate_vsqrt_7","candidate_vsqrt_8","candidate_vsqrt_9","candidate_vsqrt_10","candidate_vsqrt_11","candidate_vsqrt_12","candidate_vsqrt_13","candidate_vsqrt_14","candidate_vsqrt_15","candidate_vsqrt_16","candidate_vsqrt_17","candidate_vsqrt_18","candidate_vsqrt_19","candidate_vsqrt_20","candidate_vsqrt_21","candidate_vsqrt_22","candidate_vsqrt_23","candidate_vsqrt_24","candidate_vsqrt_25","candidate_vsqrt_26","candidate_vsqrt_27","candidate_vsqrt_28","candidate_vsqrt_29","candidate_vsqrt_30","candidate_vsqrt_31","candidate_vdiv","candidate_vdiv_1","candidate_vdiv_2","candidate_vdiv_3","candidate_vdiv_4","candidate_vdiv_5","candidate_vdiv_6","candidate_vdiv_7","candidate_vdiv_8","candidate_vdiv_9","candidate_vdiv_10","candidate_vdiv_11","candidate_vdiv_12","candidate_vdiv_13","candidate_vdiv_14","candidate_vdiv_15","candidate_vdiv_16","candidate_vdiv_17","candidate_vdiv_18","candidate_vdiv_19","candidate_vdiv_20","candidate_vdiv_21","candidate_vdiv_22","candidate_vdiv_23","candidate_vdiv_24","candidate_vdiv_25","candidate_vdiv_26","candidate_vdiv_27","candidate_vdiv_28","candidate_vdiv_29","candidate_vdiv_30","candidate_vdiv_31","candidate_vadd","candidate_vadd_1","candidate_vadd_2","candidate_vadd_3","candidate_vadd_4","candidate_vadd_5","candidate_vadd_6","candidate_vadd_7","candidate_vadd_8","candidate_vadd_9","candidate_vadd_10","candidate_vadd_11","candidate_vadd_12","candidate_vadd_13","candidate_vadd_14","candidate_vadd_15","candidate_vadd_16","candidate_vadd_17","candidate_vadd_18","candidate_vadd_19","candidate_vadd_20","candidate_vadd_21","candidate_vadd_22","candidate_vadd_23","candidate_vadd_24","candidate_vadd_25","candidate_vadd_26","candidate_vadd_27","candidate_vadd_28","candidate_vadd_29","candidate_vadd_30","candidate_vadd_31","candidate_vaddcdiv","candidate_vaddcdiv_1","candidate_vaddcdiv_2","candidate_vaddcdiv_3","candidate_vaddcdiv_4","candidate_vaddcdiv_5","candidate_vaddcdiv_6","candidate_vaddcdiv_7","candidate_vaddcdiv_8","candidate_vaddcdiv_9","candidate_vaddcdiv_10","candidate_vaddcdiv_11","candidate_vaddcdiv_12","candidate_vaddcdiv_13","candidate_vaddcdiv_14","candidate_vaddcdiv_15","candidate_vaddcdiv_16","candidate_vaddcdiv_17","candidate_vaddcdiv_18","candidate_vaddcdiv_19","candidate_vaddcdiv_20","candidate_vaddcdiv_21","candidate_vaddcdiv_22","candidate_vaddcdiv_23","candidate_vaddcdiv_24","candidate_vaddcdiv_25","candidate_vaddcdiv_26","candidate_vaddcdiv_27","candidate_vaddcdiv_28","candidate_vaddcdiv_29","candidate_vaddcdiv_30","candidate_vaddcdiv_31","candidate_vstack","out"]

def candidateDest (j : Fin 290) : RegionName := candidateDests.get j

def candidateSize (j : Fin 290) : Nat := ([512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,16384,16384] : List Nat).get j

theorem candidate_unique : Function.Injective candidateDest := by
  exact List.nodup_iff_injective_get.mp
    (nodup_of_region_name_codes candidateDests (by kernel_decide))
#axiomsClean candidate_unique

theorem candidate_step_frame {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : CandidateTrace M initial) (j : Fin 290) (q : RegionName) (offset : Nat)
    (outside : q≠candidateDest j ∨ candidateSize j≤offset) :
    (t.states (j.val+1)).mem q offset=(t.states j.val).mem q offset := by
  fin_cases j
  · exact candidate0_frame_run M (t.states 0) (t.states 1) (t.step (0 : Fin 290)) q offset outside
  · exact candidate1_frame_run M (t.states 1) (t.states 2) (t.step (1 : Fin 290)) q offset outside
  · exact candidate2_frame_run M (t.states 2) (t.states 3) (t.step (2 : Fin 290)) q offset outside
  · exact candidate3_frame_run M (t.states 3) (t.states 4) (t.step (3 : Fin 290)) q offset outside
  · exact candidate4_frame_run M (t.states 4) (t.states 5) (t.step (4 : Fin 290)) q offset outside
  · exact candidate5_frame_run M (t.states 5) (t.states 6) (t.step (5 : Fin 290)) q offset outside
  · exact candidate6_frame_run M (t.states 6) (t.states 7) (t.step (6 : Fin 290)) q offset outside
  · exact candidate7_frame_run M (t.states 7) (t.states 8) (t.step (7 : Fin 290)) q offset outside
  · exact candidate8_frame_run M (t.states 8) (t.states 9) (t.step (8 : Fin 290)) q offset outside
  · exact candidate9_frame_run M (t.states 9) (t.states 10) (t.step (9 : Fin 290)) q offset outside
  · exact candidate10_frame_run M (t.states 10) (t.states 11) (t.step (10 : Fin 290)) q offset outside
  · exact candidate11_frame_run M (t.states 11) (t.states 12) (t.step (11 : Fin 290)) q offset outside
  · exact candidate12_frame_run M (t.states 12) (t.states 13) (t.step (12 : Fin 290)) q offset outside
  · exact candidate13_frame_run M (t.states 13) (t.states 14) (t.step (13 : Fin 290)) q offset outside
  · exact candidate14_frame_run M (t.states 14) (t.states 15) (t.step (14 : Fin 290)) q offset outside
  · exact candidate15_frame_run M (t.states 15) (t.states 16) (t.step (15 : Fin 290)) q offset outside
  · exact candidate16_frame_run M (t.states 16) (t.states 17) (t.step (16 : Fin 290)) q offset outside
  · exact candidate17_frame_run M (t.states 17) (t.states 18) (t.step (17 : Fin 290)) q offset outside
  · exact candidate18_frame_run M (t.states 18) (t.states 19) (t.step (18 : Fin 290)) q offset outside
  · exact candidate19_frame_run M (t.states 19) (t.states 20) (t.step (19 : Fin 290)) q offset outside
  · exact candidate20_frame_run M (t.states 20) (t.states 21) (t.step (20 : Fin 290)) q offset outside
  · exact candidate21_frame_run M (t.states 21) (t.states 22) (t.step (21 : Fin 290)) q offset outside
  · exact candidate22_frame_run M (t.states 22) (t.states 23) (t.step (22 : Fin 290)) q offset outside
  · exact candidate23_frame_run M (t.states 23) (t.states 24) (t.step (23 : Fin 290)) q offset outside
  · exact candidate24_frame_run M (t.states 24) (t.states 25) (t.step (24 : Fin 290)) q offset outside
  · exact candidate25_frame_run M (t.states 25) (t.states 26) (t.step (25 : Fin 290)) q offset outside
  · exact candidate26_frame_run M (t.states 26) (t.states 27) (t.step (26 : Fin 290)) q offset outside
  · exact candidate27_frame_run M (t.states 27) (t.states 28) (t.step (27 : Fin 290)) q offset outside
  · exact candidate28_frame_run M (t.states 28) (t.states 29) (t.step (28 : Fin 290)) q offset outside
  · exact candidate29_frame_run M (t.states 29) (t.states 30) (t.step (29 : Fin 290)) q offset outside
  · exact candidate30_frame_run M (t.states 30) (t.states 31) (t.step (30 : Fin 290)) q offset outside
  · exact candidate31_frame_run M (t.states 31) (t.states 32) (t.step (31 : Fin 290)) q offset outside
  · exact candidate32_frame_run M (t.states 32) (t.states 33) (t.step (32 : Fin 290)) q offset outside
  · exact candidate33_frame_run M (t.states 33) (t.states 34) (t.step (33 : Fin 290)) q offset outside
  · exact candidate34_frame_run M (t.states 34) (t.states 35) (t.step (34 : Fin 290)) q offset outside
  · exact candidate35_frame_run M (t.states 35) (t.states 36) (t.step (35 : Fin 290)) q offset outside
  · exact candidate36_frame_run M (t.states 36) (t.states 37) (t.step (36 : Fin 290)) q offset outside
  · exact candidate37_frame_run M (t.states 37) (t.states 38) (t.step (37 : Fin 290)) q offset outside
  · exact candidate38_frame_run M (t.states 38) (t.states 39) (t.step (38 : Fin 290)) q offset outside
  · exact candidate39_frame_run M (t.states 39) (t.states 40) (t.step (39 : Fin 290)) q offset outside
  · exact candidate40_frame_run M (t.states 40) (t.states 41) (t.step (40 : Fin 290)) q offset outside
  · exact candidate41_frame_run M (t.states 41) (t.states 42) (t.step (41 : Fin 290)) q offset outside
  · exact candidate42_frame_run M (t.states 42) (t.states 43) (t.step (42 : Fin 290)) q offset outside
  · exact candidate43_frame_run M (t.states 43) (t.states 44) (t.step (43 : Fin 290)) q offset outside
  · exact candidate44_frame_run M (t.states 44) (t.states 45) (t.step (44 : Fin 290)) q offset outside
  · exact candidate45_frame_run M (t.states 45) (t.states 46) (t.step (45 : Fin 290)) q offset outside
  · exact candidate46_frame_run M (t.states 46) (t.states 47) (t.step (46 : Fin 290)) q offset outside
  · exact candidate47_frame_run M (t.states 47) (t.states 48) (t.step (47 : Fin 290)) q offset outside
  · exact candidate48_frame_run M (t.states 48) (t.states 49) (t.step (48 : Fin 290)) q offset outside
  · exact candidate49_frame_run M (t.states 49) (t.states 50) (t.step (49 : Fin 290)) q offset outside
  · exact candidate50_frame_run M (t.states 50) (t.states 51) (t.step (50 : Fin 290)) q offset outside
  · exact candidate51_frame_run M (t.states 51) (t.states 52) (t.step (51 : Fin 290)) q offset outside
  · exact candidate52_frame_run M (t.states 52) (t.states 53) (t.step (52 : Fin 290)) q offset outside
  · exact candidate53_frame_run M (t.states 53) (t.states 54) (t.step (53 : Fin 290)) q offset outside
  · exact candidate54_frame_run M (t.states 54) (t.states 55) (t.step (54 : Fin 290)) q offset outside
  · exact candidate55_frame_run M (t.states 55) (t.states 56) (t.step (55 : Fin 290)) q offset outside
  · exact candidate56_frame_run M (t.states 56) (t.states 57) (t.step (56 : Fin 290)) q offset outside
  · exact candidate57_frame_run M (t.states 57) (t.states 58) (t.step (57 : Fin 290)) q offset outside
  · exact candidate58_frame_run M (t.states 58) (t.states 59) (t.step (58 : Fin 290)) q offset outside
  · exact candidate59_frame_run M (t.states 59) (t.states 60) (t.step (59 : Fin 290)) q offset outside
  · exact candidate60_frame_run M (t.states 60) (t.states 61) (t.step (60 : Fin 290)) q offset outside
  · exact candidate61_frame_run M (t.states 61) (t.states 62) (t.step (61 : Fin 290)) q offset outside
  · exact candidate62_frame_run M (t.states 62) (t.states 63) (t.step (62 : Fin 290)) q offset outside
  · exact candidate63_frame_run M (t.states 63) (t.states 64) (t.step (63 : Fin 290)) q offset outside
  · exact candidate64_frame_run M (t.states 64) (t.states 65) (t.step (64 : Fin 290)) q offset outside
  · exact candidate65_frame_run M (t.states 65) (t.states 66) (t.step (65 : Fin 290)) q offset outside
  · exact candidate66_frame_run M (t.states 66) (t.states 67) (t.step (66 : Fin 290)) q offset outside
  · exact candidate67_frame_run M (t.states 67) (t.states 68) (t.step (67 : Fin 290)) q offset outside
  · exact candidate68_frame_run M (t.states 68) (t.states 69) (t.step (68 : Fin 290)) q offset outside
  · exact candidate69_frame_run M (t.states 69) (t.states 70) (t.step (69 : Fin 290)) q offset outside
  · exact candidate70_frame_run M (t.states 70) (t.states 71) (t.step (70 : Fin 290)) q offset outside
  · exact candidate71_frame_run M (t.states 71) (t.states 72) (t.step (71 : Fin 290)) q offset outside
  · exact candidate72_frame_run M (t.states 72) (t.states 73) (t.step (72 : Fin 290)) q offset outside
  · exact candidate73_frame_run M (t.states 73) (t.states 74) (t.step (73 : Fin 290)) q offset outside
  · exact candidate74_frame_run M (t.states 74) (t.states 75) (t.step (74 : Fin 290)) q offset outside
  · exact candidate75_frame_run M (t.states 75) (t.states 76) (t.step (75 : Fin 290)) q offset outside
  · exact candidate76_frame_run M (t.states 76) (t.states 77) (t.step (76 : Fin 290)) q offset outside
  · exact candidate77_frame_run M (t.states 77) (t.states 78) (t.step (77 : Fin 290)) q offset outside
  · exact candidate78_frame_run M (t.states 78) (t.states 79) (t.step (78 : Fin 290)) q offset outside
  · exact candidate79_frame_run M (t.states 79) (t.states 80) (t.step (79 : Fin 290)) q offset outside
  · exact candidate80_frame_run M (t.states 80) (t.states 81) (t.step (80 : Fin 290)) q offset outside
  · exact candidate81_frame_run M (t.states 81) (t.states 82) (t.step (81 : Fin 290)) q offset outside
  · exact candidate82_frame_run M (t.states 82) (t.states 83) (t.step (82 : Fin 290)) q offset outside
  · exact candidate83_frame_run M (t.states 83) (t.states 84) (t.step (83 : Fin 290)) q offset outside
  · exact candidate84_frame_run M (t.states 84) (t.states 85) (t.step (84 : Fin 290)) q offset outside
  · exact candidate85_frame_run M (t.states 85) (t.states 86) (t.step (85 : Fin 290)) q offset outside
  · exact candidate86_frame_run M (t.states 86) (t.states 87) (t.step (86 : Fin 290)) q offset outside
  · exact candidate87_frame_run M (t.states 87) (t.states 88) (t.step (87 : Fin 290)) q offset outside
  · exact candidate88_frame_run M (t.states 88) (t.states 89) (t.step (88 : Fin 290)) q offset outside
  · exact candidate89_frame_run M (t.states 89) (t.states 90) (t.step (89 : Fin 290)) q offset outside
  · exact candidate90_frame_run M (t.states 90) (t.states 91) (t.step (90 : Fin 290)) q offset outside
  · exact candidate91_frame_run M (t.states 91) (t.states 92) (t.step (91 : Fin 290)) q offset outside
  · exact candidate92_frame_run M (t.states 92) (t.states 93) (t.step (92 : Fin 290)) q offset outside
  · exact candidate93_frame_run M (t.states 93) (t.states 94) (t.step (93 : Fin 290)) q offset outside
  · exact candidate94_frame_run M (t.states 94) (t.states 95) (t.step (94 : Fin 290)) q offset outside
  · exact candidate95_frame_run M (t.states 95) (t.states 96) (t.step (95 : Fin 290)) q offset outside
  · exact candidate96_frame_run M (t.states 96) (t.states 97) (t.step (96 : Fin 290)) q offset outside
  · exact candidate97_frame_run M (t.states 97) (t.states 98) (t.step (97 : Fin 290)) q offset outside
  · exact candidate98_frame_run M (t.states 98) (t.states 99) (t.step (98 : Fin 290)) q offset outside
  · exact candidate99_frame_run M (t.states 99) (t.states 100) (t.step (99 : Fin 290)) q offset outside
  · exact candidate100_frame_run M (t.states 100) (t.states 101) (t.step (100 : Fin 290)) q offset outside
  · exact candidate101_frame_run M (t.states 101) (t.states 102) (t.step (101 : Fin 290)) q offset outside
  · exact candidate102_frame_run M (t.states 102) (t.states 103) (t.step (102 : Fin 290)) q offset outside
  · exact candidate103_frame_run M (t.states 103) (t.states 104) (t.step (103 : Fin 290)) q offset outside
  · exact candidate104_frame_run M (t.states 104) (t.states 105) (t.step (104 : Fin 290)) q offset outside
  · exact candidate105_frame_run M (t.states 105) (t.states 106) (t.step (105 : Fin 290)) q offset outside
  · exact candidate106_frame_run M (t.states 106) (t.states 107) (t.step (106 : Fin 290)) q offset outside
  · exact candidate107_frame_run M (t.states 107) (t.states 108) (t.step (107 : Fin 290)) q offset outside
  · exact candidate108_frame_run M (t.states 108) (t.states 109) (t.step (108 : Fin 290)) q offset outside
  · exact candidate109_frame_run M (t.states 109) (t.states 110) (t.step (109 : Fin 290)) q offset outside
  · exact candidate110_frame_run M (t.states 110) (t.states 111) (t.step (110 : Fin 290)) q offset outside
  · exact candidate111_frame_run M (t.states 111) (t.states 112) (t.step (111 : Fin 290)) q offset outside
  · exact candidate112_frame_run M (t.states 112) (t.states 113) (t.step (112 : Fin 290)) q offset outside
  · exact candidate113_frame_run M (t.states 113) (t.states 114) (t.step (113 : Fin 290)) q offset outside
  · exact candidate114_frame_run M (t.states 114) (t.states 115) (t.step (114 : Fin 290)) q offset outside
  · exact candidate115_frame_run M (t.states 115) (t.states 116) (t.step (115 : Fin 290)) q offset outside
  · exact candidate116_frame_run M (t.states 116) (t.states 117) (t.step (116 : Fin 290)) q offset outside
  · exact candidate117_frame_run M (t.states 117) (t.states 118) (t.step (117 : Fin 290)) q offset outside
  · exact candidate118_frame_run M (t.states 118) (t.states 119) (t.step (118 : Fin 290)) q offset outside
  · exact candidate119_frame_run M (t.states 119) (t.states 120) (t.step (119 : Fin 290)) q offset outside
  · exact candidate120_frame_run M (t.states 120) (t.states 121) (t.step (120 : Fin 290)) q offset outside
  · exact candidate121_frame_run M (t.states 121) (t.states 122) (t.step (121 : Fin 290)) q offset outside
  · exact candidate122_frame_run M (t.states 122) (t.states 123) (t.step (122 : Fin 290)) q offset outside
  · exact candidate123_frame_run M (t.states 123) (t.states 124) (t.step (123 : Fin 290)) q offset outside
  · exact candidate124_frame_run M (t.states 124) (t.states 125) (t.step (124 : Fin 290)) q offset outside
  · exact candidate125_frame_run M (t.states 125) (t.states 126) (t.step (125 : Fin 290)) q offset outside
  · exact candidate126_frame_run M (t.states 126) (t.states 127) (t.step (126 : Fin 290)) q offset outside
  · exact candidate127_frame_run M (t.states 127) (t.states 128) (t.step (127 : Fin 290)) q offset outside
  · exact candidate128_frame_run M (t.states 128) (t.states 129) (t.step (128 : Fin 290)) q offset outside
  · exact candidate129_frame_run M (t.states 129) (t.states 130) (t.step (129 : Fin 290)) q offset outside
  · exact candidate130_frame_run M (t.states 130) (t.states 131) (t.step (130 : Fin 290)) q offset outside
  · exact candidate131_frame_run M (t.states 131) (t.states 132) (t.step (131 : Fin 290)) q offset outside
  · exact candidate132_frame_run M (t.states 132) (t.states 133) (t.step (132 : Fin 290)) q offset outside
  · exact candidate133_frame_run M (t.states 133) (t.states 134) (t.step (133 : Fin 290)) q offset outside
  · exact candidate134_frame_run M (t.states 134) (t.states 135) (t.step (134 : Fin 290)) q offset outside
  · exact candidate135_frame_run M (t.states 135) (t.states 136) (t.step (135 : Fin 290)) q offset outside
  · exact candidate136_frame_run M (t.states 136) (t.states 137) (t.step (136 : Fin 290)) q offset outside
  · exact candidate137_frame_run M (t.states 137) (t.states 138) (t.step (137 : Fin 290)) q offset outside
  · exact candidate138_frame_run M (t.states 138) (t.states 139) (t.step (138 : Fin 290)) q offset outside
  · exact candidate139_frame_run M (t.states 139) (t.states 140) (t.step (139 : Fin 290)) q offset outside
  · exact candidate140_frame_run M (t.states 140) (t.states 141) (t.step (140 : Fin 290)) q offset outside
  · exact candidate141_frame_run M (t.states 141) (t.states 142) (t.step (141 : Fin 290)) q offset outside
  · exact candidate142_frame_run M (t.states 142) (t.states 143) (t.step (142 : Fin 290)) q offset outside
  · exact candidate143_frame_run M (t.states 143) (t.states 144) (t.step (143 : Fin 290)) q offset outside
  · exact candidate144_frame_run M (t.states 144) (t.states 145) (t.step (144 : Fin 290)) q offset outside
  · exact candidate145_frame_run M (t.states 145) (t.states 146) (t.step (145 : Fin 290)) q offset outside
  · exact candidate146_frame_run M (t.states 146) (t.states 147) (t.step (146 : Fin 290)) q offset outside
  · exact candidate147_frame_run M (t.states 147) (t.states 148) (t.step (147 : Fin 290)) q offset outside
  · exact candidate148_frame_run M (t.states 148) (t.states 149) (t.step (148 : Fin 290)) q offset outside
  · exact candidate149_frame_run M (t.states 149) (t.states 150) (t.step (149 : Fin 290)) q offset outside
  · exact candidate150_frame_run M (t.states 150) (t.states 151) (t.step (150 : Fin 290)) q offset outside
  · exact candidate151_frame_run M (t.states 151) (t.states 152) (t.step (151 : Fin 290)) q offset outside
  · exact candidate152_frame_run M (t.states 152) (t.states 153) (t.step (152 : Fin 290)) q offset outside
  · exact candidate153_frame_run M (t.states 153) (t.states 154) (t.step (153 : Fin 290)) q offset outside
  · exact candidate154_frame_run M (t.states 154) (t.states 155) (t.step (154 : Fin 290)) q offset outside
  · exact candidate155_frame_run M (t.states 155) (t.states 156) (t.step (155 : Fin 290)) q offset outside
  · exact candidate156_frame_run M (t.states 156) (t.states 157) (t.step (156 : Fin 290)) q offset outside
  · exact candidate157_frame_run M (t.states 157) (t.states 158) (t.step (157 : Fin 290)) q offset outside
  · exact candidate158_frame_run M (t.states 158) (t.states 159) (t.step (158 : Fin 290)) q offset outside
  · exact candidate159_frame_run M (t.states 159) (t.states 160) (t.step (159 : Fin 290)) q offset outside
  · exact candidate160_frame_run M (t.states 160) (t.states 161) (t.step (160 : Fin 290)) q offset outside
  · exact candidate161_frame_run M (t.states 161) (t.states 162) (t.step (161 : Fin 290)) q offset outside
  · exact candidate162_frame_run M (t.states 162) (t.states 163) (t.step (162 : Fin 290)) q offset outside
  · exact candidate163_frame_run M (t.states 163) (t.states 164) (t.step (163 : Fin 290)) q offset outside
  · exact candidate164_frame_run M (t.states 164) (t.states 165) (t.step (164 : Fin 290)) q offset outside
  · exact candidate165_frame_run M (t.states 165) (t.states 166) (t.step (165 : Fin 290)) q offset outside
  · exact candidate166_frame_run M (t.states 166) (t.states 167) (t.step (166 : Fin 290)) q offset outside
  · exact candidate167_frame_run M (t.states 167) (t.states 168) (t.step (167 : Fin 290)) q offset outside
  · exact candidate168_frame_run M (t.states 168) (t.states 169) (t.step (168 : Fin 290)) q offset outside
  · exact candidate169_frame_run M (t.states 169) (t.states 170) (t.step (169 : Fin 290)) q offset outside
  · exact candidate170_frame_run M (t.states 170) (t.states 171) (t.step (170 : Fin 290)) q offset outside
  · exact candidate171_frame_run M (t.states 171) (t.states 172) (t.step (171 : Fin 290)) q offset outside
  · exact candidate172_frame_run M (t.states 172) (t.states 173) (t.step (172 : Fin 290)) q offset outside
  · exact candidate173_frame_run M (t.states 173) (t.states 174) (t.step (173 : Fin 290)) q offset outside
  · exact candidate174_frame_run M (t.states 174) (t.states 175) (t.step (174 : Fin 290)) q offset outside
  · exact candidate175_frame_run M (t.states 175) (t.states 176) (t.step (175 : Fin 290)) q offset outside
  · exact candidate176_frame_run M (t.states 176) (t.states 177) (t.step (176 : Fin 290)) q offset outside
  · exact candidate177_frame_run M (t.states 177) (t.states 178) (t.step (177 : Fin 290)) q offset outside
  · exact candidate178_frame_run M (t.states 178) (t.states 179) (t.step (178 : Fin 290)) q offset outside
  · exact candidate179_frame_run M (t.states 179) (t.states 180) (t.step (179 : Fin 290)) q offset outside
  · exact candidate180_frame_run M (t.states 180) (t.states 181) (t.step (180 : Fin 290)) q offset outside
  · exact candidate181_frame_run M (t.states 181) (t.states 182) (t.step (181 : Fin 290)) q offset outside
  · exact candidate182_frame_run M (t.states 182) (t.states 183) (t.step (182 : Fin 290)) q offset outside
  · exact candidate183_frame_run M (t.states 183) (t.states 184) (t.step (183 : Fin 290)) q offset outside
  · exact candidate184_frame_run M (t.states 184) (t.states 185) (t.step (184 : Fin 290)) q offset outside
  · exact candidate185_frame_run M (t.states 185) (t.states 186) (t.step (185 : Fin 290)) q offset outside
  · exact candidate186_frame_run M (t.states 186) (t.states 187) (t.step (186 : Fin 290)) q offset outside
  · exact candidate187_frame_run M (t.states 187) (t.states 188) (t.step (187 : Fin 290)) q offset outside
  · exact candidate188_frame_run M (t.states 188) (t.states 189) (t.step (188 : Fin 290)) q offset outside
  · exact candidate189_frame_run M (t.states 189) (t.states 190) (t.step (189 : Fin 290)) q offset outside
  · exact candidate190_frame_run M (t.states 190) (t.states 191) (t.step (190 : Fin 290)) q offset outside
  · exact candidate191_frame_run M (t.states 191) (t.states 192) (t.step (191 : Fin 290)) q offset outside
  · exact candidate192_frame_run M (t.states 192) (t.states 193) (t.step (192 : Fin 290)) q offset outside
  · exact candidate193_frame_run M (t.states 193) (t.states 194) (t.step (193 : Fin 290)) q offset outside
  · exact candidate194_frame_run M (t.states 194) (t.states 195) (t.step (194 : Fin 290)) q offset outside
  · exact candidate195_frame_run M (t.states 195) (t.states 196) (t.step (195 : Fin 290)) q offset outside
  · exact candidate196_frame_run M (t.states 196) (t.states 197) (t.step (196 : Fin 290)) q offset outside
  · exact candidate197_frame_run M (t.states 197) (t.states 198) (t.step (197 : Fin 290)) q offset outside
  · exact candidate198_frame_run M (t.states 198) (t.states 199) (t.step (198 : Fin 290)) q offset outside
  · exact candidate199_frame_run M (t.states 199) (t.states 200) (t.step (199 : Fin 290)) q offset outside
  · exact candidate200_frame_run M (t.states 200) (t.states 201) (t.step (200 : Fin 290)) q offset outside
  · exact candidate201_frame_run M (t.states 201) (t.states 202) (t.step (201 : Fin 290)) q offset outside
  · exact candidate202_frame_run M (t.states 202) (t.states 203) (t.step (202 : Fin 290)) q offset outside
  · exact candidate203_frame_run M (t.states 203) (t.states 204) (t.step (203 : Fin 290)) q offset outside
  · exact candidate204_frame_run M (t.states 204) (t.states 205) (t.step (204 : Fin 290)) q offset outside
  · exact candidate205_frame_run M (t.states 205) (t.states 206) (t.step (205 : Fin 290)) q offset outside
  · exact candidate206_frame_run M (t.states 206) (t.states 207) (t.step (206 : Fin 290)) q offset outside
  · exact candidate207_frame_run M (t.states 207) (t.states 208) (t.step (207 : Fin 290)) q offset outside
  · exact candidate208_frame_run M (t.states 208) (t.states 209) (t.step (208 : Fin 290)) q offset outside
  · exact candidate209_frame_run M (t.states 209) (t.states 210) (t.step (209 : Fin 290)) q offset outside
  · exact candidate210_frame_run M (t.states 210) (t.states 211) (t.step (210 : Fin 290)) q offset outside
  · exact candidate211_frame_run M (t.states 211) (t.states 212) (t.step (211 : Fin 290)) q offset outside
  · exact candidate212_frame_run M (t.states 212) (t.states 213) (t.step (212 : Fin 290)) q offset outside
  · exact candidate213_frame_run M (t.states 213) (t.states 214) (t.step (213 : Fin 290)) q offset outside
  · exact candidate214_frame_run M (t.states 214) (t.states 215) (t.step (214 : Fin 290)) q offset outside
  · exact candidate215_frame_run M (t.states 215) (t.states 216) (t.step (215 : Fin 290)) q offset outside
  · exact candidate216_frame_run M (t.states 216) (t.states 217) (t.step (216 : Fin 290)) q offset outside
  · exact candidate217_frame_run M (t.states 217) (t.states 218) (t.step (217 : Fin 290)) q offset outside
  · exact candidate218_frame_run M (t.states 218) (t.states 219) (t.step (218 : Fin 290)) q offset outside
  · exact candidate219_frame_run M (t.states 219) (t.states 220) (t.step (219 : Fin 290)) q offset outside
  · exact candidate220_frame_run M (t.states 220) (t.states 221) (t.step (220 : Fin 290)) q offset outside
  · exact candidate221_frame_run M (t.states 221) (t.states 222) (t.step (221 : Fin 290)) q offset outside
  · exact candidate222_frame_run M (t.states 222) (t.states 223) (t.step (222 : Fin 290)) q offset outside
  · exact candidate223_frame_run M (t.states 223) (t.states 224) (t.step (223 : Fin 290)) q offset outside
  · exact candidate224_frame_run M (t.states 224) (t.states 225) (t.step (224 : Fin 290)) q offset outside
  · exact candidate225_frame_run M (t.states 225) (t.states 226) (t.step (225 : Fin 290)) q offset outside
  · exact candidate226_frame_run M (t.states 226) (t.states 227) (t.step (226 : Fin 290)) q offset outside
  · exact candidate227_frame_run M (t.states 227) (t.states 228) (t.step (227 : Fin 290)) q offset outside
  · exact candidate228_frame_run M (t.states 228) (t.states 229) (t.step (228 : Fin 290)) q offset outside
  · exact candidate229_frame_run M (t.states 229) (t.states 230) (t.step (229 : Fin 290)) q offset outside
  · exact candidate230_frame_run M (t.states 230) (t.states 231) (t.step (230 : Fin 290)) q offset outside
  · exact candidate231_frame_run M (t.states 231) (t.states 232) (t.step (231 : Fin 290)) q offset outside
  · exact candidate232_frame_run M (t.states 232) (t.states 233) (t.step (232 : Fin 290)) q offset outside
  · exact candidate233_frame_run M (t.states 233) (t.states 234) (t.step (233 : Fin 290)) q offset outside
  · exact candidate234_frame_run M (t.states 234) (t.states 235) (t.step (234 : Fin 290)) q offset outside
  · exact candidate235_frame_run M (t.states 235) (t.states 236) (t.step (235 : Fin 290)) q offset outside
  · exact candidate236_frame_run M (t.states 236) (t.states 237) (t.step (236 : Fin 290)) q offset outside
  · exact candidate237_frame_run M (t.states 237) (t.states 238) (t.step (237 : Fin 290)) q offset outside
  · exact candidate238_frame_run M (t.states 238) (t.states 239) (t.step (238 : Fin 290)) q offset outside
  · exact candidate239_frame_run M (t.states 239) (t.states 240) (t.step (239 : Fin 290)) q offset outside
  · exact candidate240_frame_run M (t.states 240) (t.states 241) (t.step (240 : Fin 290)) q offset outside
  · exact candidate241_frame_run M (t.states 241) (t.states 242) (t.step (241 : Fin 290)) q offset outside
  · exact candidate242_frame_run M (t.states 242) (t.states 243) (t.step (242 : Fin 290)) q offset outside
  · exact candidate243_frame_run M (t.states 243) (t.states 244) (t.step (243 : Fin 290)) q offset outside
  · exact candidate244_frame_run M (t.states 244) (t.states 245) (t.step (244 : Fin 290)) q offset outside
  · exact candidate245_frame_run M (t.states 245) (t.states 246) (t.step (245 : Fin 290)) q offset outside
  · exact candidate246_frame_run M (t.states 246) (t.states 247) (t.step (246 : Fin 290)) q offset outside
  · exact candidate247_frame_run M (t.states 247) (t.states 248) (t.step (247 : Fin 290)) q offset outside
  · exact candidate248_frame_run M (t.states 248) (t.states 249) (t.step (248 : Fin 290)) q offset outside
  · exact candidate249_frame_run M (t.states 249) (t.states 250) (t.step (249 : Fin 290)) q offset outside
  · exact candidate250_frame_run M (t.states 250) (t.states 251) (t.step (250 : Fin 290)) q offset outside
  · exact candidate251_frame_run M (t.states 251) (t.states 252) (t.step (251 : Fin 290)) q offset outside
  · exact candidate252_frame_run M (t.states 252) (t.states 253) (t.step (252 : Fin 290)) q offset outside
  · exact candidate253_frame_run M (t.states 253) (t.states 254) (t.step (253 : Fin 290)) q offset outside
  · exact candidate254_frame_run M (t.states 254) (t.states 255) (t.step (254 : Fin 290)) q offset outside
  · exact candidate255_frame_run M (t.states 255) (t.states 256) (t.step (255 : Fin 290)) q offset outside
  · exact candidate256_frame_run M (t.states 256) (t.states 257) (t.step (256 : Fin 290)) q offset outside
  · exact candidate257_frame_run M (t.states 257) (t.states 258) (t.step (257 : Fin 290)) q offset outside
  · exact candidate258_frame_run M (t.states 258) (t.states 259) (t.step (258 : Fin 290)) q offset outside
  · exact candidate259_frame_run M (t.states 259) (t.states 260) (t.step (259 : Fin 290)) q offset outside
  · exact candidate260_frame_run M (t.states 260) (t.states 261) (t.step (260 : Fin 290)) q offset outside
  · exact candidate261_frame_run M (t.states 261) (t.states 262) (t.step (261 : Fin 290)) q offset outside
  · exact candidate262_frame_run M (t.states 262) (t.states 263) (t.step (262 : Fin 290)) q offset outside
  · exact candidate263_frame_run M (t.states 263) (t.states 264) (t.step (263 : Fin 290)) q offset outside
  · exact candidate264_frame_run M (t.states 264) (t.states 265) (t.step (264 : Fin 290)) q offset outside
  · exact candidate265_frame_run M (t.states 265) (t.states 266) (t.step (265 : Fin 290)) q offset outside
  · exact candidate266_frame_run M (t.states 266) (t.states 267) (t.step (266 : Fin 290)) q offset outside
  · exact candidate267_frame_run M (t.states 267) (t.states 268) (t.step (267 : Fin 290)) q offset outside
  · exact candidate268_frame_run M (t.states 268) (t.states 269) (t.step (268 : Fin 290)) q offset outside
  · exact candidate269_frame_run M (t.states 269) (t.states 270) (t.step (269 : Fin 290)) q offset outside
  · exact candidate270_frame_run M (t.states 270) (t.states 271) (t.step (270 : Fin 290)) q offset outside
  · exact candidate271_frame_run M (t.states 271) (t.states 272) (t.step (271 : Fin 290)) q offset outside
  · exact candidate272_frame_run M (t.states 272) (t.states 273) (t.step (272 : Fin 290)) q offset outside
  · exact candidate273_frame_run M (t.states 273) (t.states 274) (t.step (273 : Fin 290)) q offset outside
  · exact candidate274_frame_run M (t.states 274) (t.states 275) (t.step (274 : Fin 290)) q offset outside
  · exact candidate275_frame_run M (t.states 275) (t.states 276) (t.step (275 : Fin 290)) q offset outside
  · exact candidate276_frame_run M (t.states 276) (t.states 277) (t.step (276 : Fin 290)) q offset outside
  · exact candidate277_frame_run M (t.states 277) (t.states 278) (t.step (277 : Fin 290)) q offset outside
  · exact candidate278_frame_run M (t.states 278) (t.states 279) (t.step (278 : Fin 290)) q offset outside
  · exact candidate279_frame_run M (t.states 279) (t.states 280) (t.step (279 : Fin 290)) q offset outside
  · exact candidate280_frame_run M (t.states 280) (t.states 281) (t.step (280 : Fin 290)) q offset outside
  · exact candidate281_frame_run M (t.states 281) (t.states 282) (t.step (281 : Fin 290)) q offset outside
  · exact candidate282_frame_run M (t.states 282) (t.states 283) (t.step (282 : Fin 290)) q offset outside
  · exact candidate283_frame_run M (t.states 283) (t.states 284) (t.step (283 : Fin 290)) q offset outside
  · exact candidate284_frame_run M (t.states 284) (t.states 285) (t.step (284 : Fin 290)) q offset outside
  · exact candidate285_frame_run M (t.states 285) (t.states 286) (t.step (285 : Fin 290)) q offset outside
  · exact candidate286_frame_run M (t.states 286) (t.states 287) (t.step (286 : Fin 290)) q offset outside
  · exact candidate287_frame_run M (t.states 287) (t.states 288) (t.step (287 : Fin 290)) q offset outside
  · exact candidate288_frame_run M (t.states 288) (t.states 289) (t.step (288 : Fin 290)) q offset outside
  · exact candidate289_frame_run M (t.states 289) (t.states 290) (t.step (289 : Fin 290)) q offset outside
#axiomsClean candidate_step_frame

theorem candidate_parameter0_untouched (j : Fin 290) : ("parameter0" : RegionName)≠candidateDest j := by
  have mem : candidateDest j ∈ candidateDests := List.get_mem candidateDests j
  have absent : ("parameter0" : RegionName)∉candidateDests := by kernel_decide
  intro same
  exact absent (same ▸ mem)
#axiomsClean candidate_parameter0_untouched

theorem candidate_input0_untouched (j : Fin 290) : ("input0" : RegionName)≠candidateDest j := by
  have mem : candidateDest j ∈ candidateDests := List.get_mem candidateDests j
  have absent : ("input0" : RegionName)∉candidateDests := by kernel_decide
  intro same
  exact absent (same ▸ mem)
#axiomsClean candidate_input0_untouched

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
