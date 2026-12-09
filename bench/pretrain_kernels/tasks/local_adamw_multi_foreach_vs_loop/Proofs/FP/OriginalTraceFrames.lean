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

def originalDests : List RegionName := ["vto_copy","vmul","vlerp","vmul_1","vaddcmul","vsqrt","vdiv","vadd","vaddcdiv","vto_copy_1","vmul_2","vlerp_1","vmul_3","vaddcmul_1","vsqrt_1","vdiv_1","vadd_1","vaddcdiv_1","vto_copy_2","vmul_4","vlerp_2","vmul_5","vaddcmul_2","vsqrt_2","vdiv_2","vadd_2","vaddcdiv_2","vto_copy_3","vmul_6","vlerp_3","vmul_7","vaddcmul_3","vsqrt_3","vdiv_3","vadd_3","vaddcdiv_3","vto_copy_4","vmul_8","vlerp_4","vmul_9","vaddcmul_4","vsqrt_4","vdiv_4","vadd_4","vaddcdiv_4","vto_copy_5","vmul_10","vlerp_5","vmul_11","vaddcmul_5","vsqrt_5","vdiv_5","vadd_5","vaddcdiv_5","vto_copy_6","vmul_12","vlerp_6","vmul_13","vaddcmul_6","vsqrt_6","vdiv_6","vadd_6","vaddcdiv_6","vto_copy_7","vmul_14","vlerp_7","vmul_15","vaddcmul_7","vsqrt_7","vdiv_7","vadd_7","vaddcdiv_7","vto_copy_8","vmul_16","vlerp_8","vmul_17","vaddcmul_8","vsqrt_8","vdiv_8","vadd_8","vaddcdiv_8","vto_copy_9","vmul_18","vlerp_9","vmul_19","vaddcmul_9","vsqrt_9","vdiv_9","vadd_9","vaddcdiv_9","vto_copy_10","vmul_20","vlerp_10","vmul_21","vaddcmul_10","vsqrt_10","vdiv_10","vadd_10","vaddcdiv_10","vto_copy_11","vmul_22","vlerp_11","vmul_23","vaddcmul_11","vsqrt_11","vdiv_11","vadd_11","vaddcdiv_11","vto_copy_12","vmul_24","vlerp_12","vmul_25","vaddcmul_12","vsqrt_12","vdiv_12","vadd_12","vaddcdiv_12","vto_copy_13","vmul_26","vlerp_13","vmul_27","vaddcmul_13","vsqrt_13","vdiv_13","vadd_13","vaddcdiv_13","vto_copy_14","vmul_28","vlerp_14","vmul_29","vaddcmul_14","vsqrt_14","vdiv_14","vadd_14","vaddcdiv_14","vto_copy_15","vmul_30","vlerp_15","vmul_31","vaddcmul_15","vsqrt_15","vdiv_15","vadd_15","vaddcdiv_15","vto_copy_16","vmul_32","vlerp_16","vmul_33","vaddcmul_16","vsqrt_16","vdiv_16","vadd_16","vaddcdiv_16","vto_copy_17","vmul_34","vlerp_17","vmul_35","vaddcmul_17","vsqrt_17","vdiv_17","vadd_17","vaddcdiv_17","vto_copy_18","vmul_36","vlerp_18","vmul_37","vaddcmul_18","vsqrt_18","vdiv_18","vadd_18","vaddcdiv_18","vto_copy_19","vmul_38","vlerp_19","vmul_39","vaddcmul_19","vsqrt_19","vdiv_19","vadd_19","vaddcdiv_19","vto_copy_20","vmul_40","vlerp_20","vmul_41","vaddcmul_20","vsqrt_20","vdiv_20","vadd_20","vaddcdiv_20","vto_copy_21","vmul_42","vlerp_21","vmul_43","vaddcmul_21","vsqrt_21","vdiv_21","vadd_21","vaddcdiv_21","vto_copy_22","vmul_44","vlerp_22","vmul_45","vaddcmul_22","vsqrt_22","vdiv_22","vadd_22","vaddcdiv_22","vto_copy_23","vmul_46","vlerp_23","vmul_47","vaddcmul_23","vsqrt_23","vdiv_23","vadd_23","vaddcdiv_23","vto_copy_24","vmul_48","vlerp_24","vmul_49","vaddcmul_24","vsqrt_24","vdiv_24","vadd_24","vaddcdiv_24","vto_copy_25","vmul_50","vlerp_25","vmul_51","vaddcmul_25","vsqrt_25","vdiv_25","vadd_25","vaddcdiv_25","vto_copy_26","vmul_52","vlerp_26","vmul_53","vaddcmul_26","vsqrt_26","vdiv_26","vadd_26","vaddcdiv_26","vto_copy_27","vmul_54","vlerp_27","vmul_55","vaddcmul_27","vsqrt_27","vdiv_27","vadd_27","vaddcdiv_27","vto_copy_28","vmul_56","vlerp_28","vmul_57","vaddcmul_28","vsqrt_28","vdiv_28","vadd_28","vaddcdiv_28","vto_copy_29","vmul_58","vlerp_29","vmul_59","vaddcmul_29","vsqrt_29","vdiv_29","vadd_29","vaddcdiv_29","vto_copy_30","vmul_60","vlerp_30","vmul_61","vaddcmul_30","vsqrt_30","vdiv_30","vadd_30","vaddcdiv_30","vto_copy_31","vmul_62","vlerp_31","vmul_63","vaddcmul_31","vsqrt_31","vdiv_31","vadd_31","vaddcdiv_31","vstack","out"]

def originalDest (j : Fin 290) : RegionName := originalDests.get j

def originalSize (j : Fin 290) : Nat := ([512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,512,16384,16384] : List Nat).get j

theorem original_unique : Function.Injective originalDest := by
  exact List.nodup_iff_injective_get.mp (show originalDests.Nodup from by kernel_decide)
#axiomsClean original_unique

theorem original_step_frame {α : Type} [Inhabited α] (M : Algebra α) (initial : State α)
    (t : OriginalTrace M initial) (j : Fin 290) (q : RegionName) (offset : Nat)
    (outside : q≠originalDest j ∨ originalSize j≤offset) :
    (t.states (j.val+1)).mem q offset=(t.states j.val).mem q offset := by
  fin_cases j
  · exact original0_frame_run M (t.states 0) (t.states 1) (t.step (0 : Fin 290)) q offset outside
  · exact original1_frame_run M (t.states 1) (t.states 2) (t.step (1 : Fin 290)) q offset outside
  · exact original2_frame_run M (t.states 2) (t.states 3) (t.step (2 : Fin 290)) q offset outside
  · exact original3_frame_run M (t.states 3) (t.states 4) (t.step (3 : Fin 290)) q offset outside
  · exact original4_frame_run M (t.states 4) (t.states 5) (t.step (4 : Fin 290)) q offset outside
  · exact original5_frame_run M (t.states 5) (t.states 6) (t.step (5 : Fin 290)) q offset outside
  · exact original6_frame_run M (t.states 6) (t.states 7) (t.step (6 : Fin 290)) q offset outside
  · exact original7_frame_run M (t.states 7) (t.states 8) (t.step (7 : Fin 290)) q offset outside
  · exact original8_frame_run M (t.states 8) (t.states 9) (t.step (8 : Fin 290)) q offset outside
  · exact original9_frame_run M (t.states 9) (t.states 10) (t.step (9 : Fin 290)) q offset outside
  · exact original10_frame_run M (t.states 10) (t.states 11) (t.step (10 : Fin 290)) q offset outside
  · exact original11_frame_run M (t.states 11) (t.states 12) (t.step (11 : Fin 290)) q offset outside
  · exact original12_frame_run M (t.states 12) (t.states 13) (t.step (12 : Fin 290)) q offset outside
  · exact original13_frame_run M (t.states 13) (t.states 14) (t.step (13 : Fin 290)) q offset outside
  · exact original14_frame_run M (t.states 14) (t.states 15) (t.step (14 : Fin 290)) q offset outside
  · exact original15_frame_run M (t.states 15) (t.states 16) (t.step (15 : Fin 290)) q offset outside
  · exact original16_frame_run M (t.states 16) (t.states 17) (t.step (16 : Fin 290)) q offset outside
  · exact original17_frame_run M (t.states 17) (t.states 18) (t.step (17 : Fin 290)) q offset outside
  · exact original18_frame_run M (t.states 18) (t.states 19) (t.step (18 : Fin 290)) q offset outside
  · exact original19_frame_run M (t.states 19) (t.states 20) (t.step (19 : Fin 290)) q offset outside
  · exact original20_frame_run M (t.states 20) (t.states 21) (t.step (20 : Fin 290)) q offset outside
  · exact original21_frame_run M (t.states 21) (t.states 22) (t.step (21 : Fin 290)) q offset outside
  · exact original22_frame_run M (t.states 22) (t.states 23) (t.step (22 : Fin 290)) q offset outside
  · exact original23_frame_run M (t.states 23) (t.states 24) (t.step (23 : Fin 290)) q offset outside
  · exact original24_frame_run M (t.states 24) (t.states 25) (t.step (24 : Fin 290)) q offset outside
  · exact original25_frame_run M (t.states 25) (t.states 26) (t.step (25 : Fin 290)) q offset outside
  · exact original26_frame_run M (t.states 26) (t.states 27) (t.step (26 : Fin 290)) q offset outside
  · exact original27_frame_run M (t.states 27) (t.states 28) (t.step (27 : Fin 290)) q offset outside
  · exact original28_frame_run M (t.states 28) (t.states 29) (t.step (28 : Fin 290)) q offset outside
  · exact original29_frame_run M (t.states 29) (t.states 30) (t.step (29 : Fin 290)) q offset outside
  · exact original30_frame_run M (t.states 30) (t.states 31) (t.step (30 : Fin 290)) q offset outside
  · exact original31_frame_run M (t.states 31) (t.states 32) (t.step (31 : Fin 290)) q offset outside
  · exact original32_frame_run M (t.states 32) (t.states 33) (t.step (32 : Fin 290)) q offset outside
  · exact original33_frame_run M (t.states 33) (t.states 34) (t.step (33 : Fin 290)) q offset outside
  · exact original34_frame_run M (t.states 34) (t.states 35) (t.step (34 : Fin 290)) q offset outside
  · exact original35_frame_run M (t.states 35) (t.states 36) (t.step (35 : Fin 290)) q offset outside
  · exact original36_frame_run M (t.states 36) (t.states 37) (t.step (36 : Fin 290)) q offset outside
  · exact original37_frame_run M (t.states 37) (t.states 38) (t.step (37 : Fin 290)) q offset outside
  · exact original38_frame_run M (t.states 38) (t.states 39) (t.step (38 : Fin 290)) q offset outside
  · exact original39_frame_run M (t.states 39) (t.states 40) (t.step (39 : Fin 290)) q offset outside
  · exact original40_frame_run M (t.states 40) (t.states 41) (t.step (40 : Fin 290)) q offset outside
  · exact original41_frame_run M (t.states 41) (t.states 42) (t.step (41 : Fin 290)) q offset outside
  · exact original42_frame_run M (t.states 42) (t.states 43) (t.step (42 : Fin 290)) q offset outside
  · exact original43_frame_run M (t.states 43) (t.states 44) (t.step (43 : Fin 290)) q offset outside
  · exact original44_frame_run M (t.states 44) (t.states 45) (t.step (44 : Fin 290)) q offset outside
  · exact original45_frame_run M (t.states 45) (t.states 46) (t.step (45 : Fin 290)) q offset outside
  · exact original46_frame_run M (t.states 46) (t.states 47) (t.step (46 : Fin 290)) q offset outside
  · exact original47_frame_run M (t.states 47) (t.states 48) (t.step (47 : Fin 290)) q offset outside
  · exact original48_frame_run M (t.states 48) (t.states 49) (t.step (48 : Fin 290)) q offset outside
  · exact original49_frame_run M (t.states 49) (t.states 50) (t.step (49 : Fin 290)) q offset outside
  · exact original50_frame_run M (t.states 50) (t.states 51) (t.step (50 : Fin 290)) q offset outside
  · exact original51_frame_run M (t.states 51) (t.states 52) (t.step (51 : Fin 290)) q offset outside
  · exact original52_frame_run M (t.states 52) (t.states 53) (t.step (52 : Fin 290)) q offset outside
  · exact original53_frame_run M (t.states 53) (t.states 54) (t.step (53 : Fin 290)) q offset outside
  · exact original54_frame_run M (t.states 54) (t.states 55) (t.step (54 : Fin 290)) q offset outside
  · exact original55_frame_run M (t.states 55) (t.states 56) (t.step (55 : Fin 290)) q offset outside
  · exact original56_frame_run M (t.states 56) (t.states 57) (t.step (56 : Fin 290)) q offset outside
  · exact original57_frame_run M (t.states 57) (t.states 58) (t.step (57 : Fin 290)) q offset outside
  · exact original58_frame_run M (t.states 58) (t.states 59) (t.step (58 : Fin 290)) q offset outside
  · exact original59_frame_run M (t.states 59) (t.states 60) (t.step (59 : Fin 290)) q offset outside
  · exact original60_frame_run M (t.states 60) (t.states 61) (t.step (60 : Fin 290)) q offset outside
  · exact original61_frame_run M (t.states 61) (t.states 62) (t.step (61 : Fin 290)) q offset outside
  · exact original62_frame_run M (t.states 62) (t.states 63) (t.step (62 : Fin 290)) q offset outside
  · exact original63_frame_run M (t.states 63) (t.states 64) (t.step (63 : Fin 290)) q offset outside
  · exact original64_frame_run M (t.states 64) (t.states 65) (t.step (64 : Fin 290)) q offset outside
  · exact original65_frame_run M (t.states 65) (t.states 66) (t.step (65 : Fin 290)) q offset outside
  · exact original66_frame_run M (t.states 66) (t.states 67) (t.step (66 : Fin 290)) q offset outside
  · exact original67_frame_run M (t.states 67) (t.states 68) (t.step (67 : Fin 290)) q offset outside
  · exact original68_frame_run M (t.states 68) (t.states 69) (t.step (68 : Fin 290)) q offset outside
  · exact original69_frame_run M (t.states 69) (t.states 70) (t.step (69 : Fin 290)) q offset outside
  · exact original70_frame_run M (t.states 70) (t.states 71) (t.step (70 : Fin 290)) q offset outside
  · exact original71_frame_run M (t.states 71) (t.states 72) (t.step (71 : Fin 290)) q offset outside
  · exact original72_frame_run M (t.states 72) (t.states 73) (t.step (72 : Fin 290)) q offset outside
  · exact original73_frame_run M (t.states 73) (t.states 74) (t.step (73 : Fin 290)) q offset outside
  · exact original74_frame_run M (t.states 74) (t.states 75) (t.step (74 : Fin 290)) q offset outside
  · exact original75_frame_run M (t.states 75) (t.states 76) (t.step (75 : Fin 290)) q offset outside
  · exact original76_frame_run M (t.states 76) (t.states 77) (t.step (76 : Fin 290)) q offset outside
  · exact original77_frame_run M (t.states 77) (t.states 78) (t.step (77 : Fin 290)) q offset outside
  · exact original78_frame_run M (t.states 78) (t.states 79) (t.step (78 : Fin 290)) q offset outside
  · exact original79_frame_run M (t.states 79) (t.states 80) (t.step (79 : Fin 290)) q offset outside
  · exact original80_frame_run M (t.states 80) (t.states 81) (t.step (80 : Fin 290)) q offset outside
  · exact original81_frame_run M (t.states 81) (t.states 82) (t.step (81 : Fin 290)) q offset outside
  · exact original82_frame_run M (t.states 82) (t.states 83) (t.step (82 : Fin 290)) q offset outside
  · exact original83_frame_run M (t.states 83) (t.states 84) (t.step (83 : Fin 290)) q offset outside
  · exact original84_frame_run M (t.states 84) (t.states 85) (t.step (84 : Fin 290)) q offset outside
  · exact original85_frame_run M (t.states 85) (t.states 86) (t.step (85 : Fin 290)) q offset outside
  · exact original86_frame_run M (t.states 86) (t.states 87) (t.step (86 : Fin 290)) q offset outside
  · exact original87_frame_run M (t.states 87) (t.states 88) (t.step (87 : Fin 290)) q offset outside
  · exact original88_frame_run M (t.states 88) (t.states 89) (t.step (88 : Fin 290)) q offset outside
  · exact original89_frame_run M (t.states 89) (t.states 90) (t.step (89 : Fin 290)) q offset outside
  · exact original90_frame_run M (t.states 90) (t.states 91) (t.step (90 : Fin 290)) q offset outside
  · exact original91_frame_run M (t.states 91) (t.states 92) (t.step (91 : Fin 290)) q offset outside
  · exact original92_frame_run M (t.states 92) (t.states 93) (t.step (92 : Fin 290)) q offset outside
  · exact original93_frame_run M (t.states 93) (t.states 94) (t.step (93 : Fin 290)) q offset outside
  · exact original94_frame_run M (t.states 94) (t.states 95) (t.step (94 : Fin 290)) q offset outside
  · exact original95_frame_run M (t.states 95) (t.states 96) (t.step (95 : Fin 290)) q offset outside
  · exact original96_frame_run M (t.states 96) (t.states 97) (t.step (96 : Fin 290)) q offset outside
  · exact original97_frame_run M (t.states 97) (t.states 98) (t.step (97 : Fin 290)) q offset outside
  · exact original98_frame_run M (t.states 98) (t.states 99) (t.step (98 : Fin 290)) q offset outside
  · exact original99_frame_run M (t.states 99) (t.states 100) (t.step (99 : Fin 290)) q offset outside
  · exact original100_frame_run M (t.states 100) (t.states 101) (t.step (100 : Fin 290)) q offset outside
  · exact original101_frame_run M (t.states 101) (t.states 102) (t.step (101 : Fin 290)) q offset outside
  · exact original102_frame_run M (t.states 102) (t.states 103) (t.step (102 : Fin 290)) q offset outside
  · exact original103_frame_run M (t.states 103) (t.states 104) (t.step (103 : Fin 290)) q offset outside
  · exact original104_frame_run M (t.states 104) (t.states 105) (t.step (104 : Fin 290)) q offset outside
  · exact original105_frame_run M (t.states 105) (t.states 106) (t.step (105 : Fin 290)) q offset outside
  · exact original106_frame_run M (t.states 106) (t.states 107) (t.step (106 : Fin 290)) q offset outside
  · exact original107_frame_run M (t.states 107) (t.states 108) (t.step (107 : Fin 290)) q offset outside
  · exact original108_frame_run M (t.states 108) (t.states 109) (t.step (108 : Fin 290)) q offset outside
  · exact original109_frame_run M (t.states 109) (t.states 110) (t.step (109 : Fin 290)) q offset outside
  · exact original110_frame_run M (t.states 110) (t.states 111) (t.step (110 : Fin 290)) q offset outside
  · exact original111_frame_run M (t.states 111) (t.states 112) (t.step (111 : Fin 290)) q offset outside
  · exact original112_frame_run M (t.states 112) (t.states 113) (t.step (112 : Fin 290)) q offset outside
  · exact original113_frame_run M (t.states 113) (t.states 114) (t.step (113 : Fin 290)) q offset outside
  · exact original114_frame_run M (t.states 114) (t.states 115) (t.step (114 : Fin 290)) q offset outside
  · exact original115_frame_run M (t.states 115) (t.states 116) (t.step (115 : Fin 290)) q offset outside
  · exact original116_frame_run M (t.states 116) (t.states 117) (t.step (116 : Fin 290)) q offset outside
  · exact original117_frame_run M (t.states 117) (t.states 118) (t.step (117 : Fin 290)) q offset outside
  · exact original118_frame_run M (t.states 118) (t.states 119) (t.step (118 : Fin 290)) q offset outside
  · exact original119_frame_run M (t.states 119) (t.states 120) (t.step (119 : Fin 290)) q offset outside
  · exact original120_frame_run M (t.states 120) (t.states 121) (t.step (120 : Fin 290)) q offset outside
  · exact original121_frame_run M (t.states 121) (t.states 122) (t.step (121 : Fin 290)) q offset outside
  · exact original122_frame_run M (t.states 122) (t.states 123) (t.step (122 : Fin 290)) q offset outside
  · exact original123_frame_run M (t.states 123) (t.states 124) (t.step (123 : Fin 290)) q offset outside
  · exact original124_frame_run M (t.states 124) (t.states 125) (t.step (124 : Fin 290)) q offset outside
  · exact original125_frame_run M (t.states 125) (t.states 126) (t.step (125 : Fin 290)) q offset outside
  · exact original126_frame_run M (t.states 126) (t.states 127) (t.step (126 : Fin 290)) q offset outside
  · exact original127_frame_run M (t.states 127) (t.states 128) (t.step (127 : Fin 290)) q offset outside
  · exact original128_frame_run M (t.states 128) (t.states 129) (t.step (128 : Fin 290)) q offset outside
  · exact original129_frame_run M (t.states 129) (t.states 130) (t.step (129 : Fin 290)) q offset outside
  · exact original130_frame_run M (t.states 130) (t.states 131) (t.step (130 : Fin 290)) q offset outside
  · exact original131_frame_run M (t.states 131) (t.states 132) (t.step (131 : Fin 290)) q offset outside
  · exact original132_frame_run M (t.states 132) (t.states 133) (t.step (132 : Fin 290)) q offset outside
  · exact original133_frame_run M (t.states 133) (t.states 134) (t.step (133 : Fin 290)) q offset outside
  · exact original134_frame_run M (t.states 134) (t.states 135) (t.step (134 : Fin 290)) q offset outside
  · exact original135_frame_run M (t.states 135) (t.states 136) (t.step (135 : Fin 290)) q offset outside
  · exact original136_frame_run M (t.states 136) (t.states 137) (t.step (136 : Fin 290)) q offset outside
  · exact original137_frame_run M (t.states 137) (t.states 138) (t.step (137 : Fin 290)) q offset outside
  · exact original138_frame_run M (t.states 138) (t.states 139) (t.step (138 : Fin 290)) q offset outside
  · exact original139_frame_run M (t.states 139) (t.states 140) (t.step (139 : Fin 290)) q offset outside
  · exact original140_frame_run M (t.states 140) (t.states 141) (t.step (140 : Fin 290)) q offset outside
  · exact original141_frame_run M (t.states 141) (t.states 142) (t.step (141 : Fin 290)) q offset outside
  · exact original142_frame_run M (t.states 142) (t.states 143) (t.step (142 : Fin 290)) q offset outside
  · exact original143_frame_run M (t.states 143) (t.states 144) (t.step (143 : Fin 290)) q offset outside
  · exact original144_frame_run M (t.states 144) (t.states 145) (t.step (144 : Fin 290)) q offset outside
  · exact original145_frame_run M (t.states 145) (t.states 146) (t.step (145 : Fin 290)) q offset outside
  · exact original146_frame_run M (t.states 146) (t.states 147) (t.step (146 : Fin 290)) q offset outside
  · exact original147_frame_run M (t.states 147) (t.states 148) (t.step (147 : Fin 290)) q offset outside
  · exact original148_frame_run M (t.states 148) (t.states 149) (t.step (148 : Fin 290)) q offset outside
  · exact original149_frame_run M (t.states 149) (t.states 150) (t.step (149 : Fin 290)) q offset outside
  · exact original150_frame_run M (t.states 150) (t.states 151) (t.step (150 : Fin 290)) q offset outside
  · exact original151_frame_run M (t.states 151) (t.states 152) (t.step (151 : Fin 290)) q offset outside
  · exact original152_frame_run M (t.states 152) (t.states 153) (t.step (152 : Fin 290)) q offset outside
  · exact original153_frame_run M (t.states 153) (t.states 154) (t.step (153 : Fin 290)) q offset outside
  · exact original154_frame_run M (t.states 154) (t.states 155) (t.step (154 : Fin 290)) q offset outside
  · exact original155_frame_run M (t.states 155) (t.states 156) (t.step (155 : Fin 290)) q offset outside
  · exact original156_frame_run M (t.states 156) (t.states 157) (t.step (156 : Fin 290)) q offset outside
  · exact original157_frame_run M (t.states 157) (t.states 158) (t.step (157 : Fin 290)) q offset outside
  · exact original158_frame_run M (t.states 158) (t.states 159) (t.step (158 : Fin 290)) q offset outside
  · exact original159_frame_run M (t.states 159) (t.states 160) (t.step (159 : Fin 290)) q offset outside
  · exact original160_frame_run M (t.states 160) (t.states 161) (t.step (160 : Fin 290)) q offset outside
  · exact original161_frame_run M (t.states 161) (t.states 162) (t.step (161 : Fin 290)) q offset outside
  · exact original162_frame_run M (t.states 162) (t.states 163) (t.step (162 : Fin 290)) q offset outside
  · exact original163_frame_run M (t.states 163) (t.states 164) (t.step (163 : Fin 290)) q offset outside
  · exact original164_frame_run M (t.states 164) (t.states 165) (t.step (164 : Fin 290)) q offset outside
  · exact original165_frame_run M (t.states 165) (t.states 166) (t.step (165 : Fin 290)) q offset outside
  · exact original166_frame_run M (t.states 166) (t.states 167) (t.step (166 : Fin 290)) q offset outside
  · exact original167_frame_run M (t.states 167) (t.states 168) (t.step (167 : Fin 290)) q offset outside
  · exact original168_frame_run M (t.states 168) (t.states 169) (t.step (168 : Fin 290)) q offset outside
  · exact original169_frame_run M (t.states 169) (t.states 170) (t.step (169 : Fin 290)) q offset outside
  · exact original170_frame_run M (t.states 170) (t.states 171) (t.step (170 : Fin 290)) q offset outside
  · exact original171_frame_run M (t.states 171) (t.states 172) (t.step (171 : Fin 290)) q offset outside
  · exact original172_frame_run M (t.states 172) (t.states 173) (t.step (172 : Fin 290)) q offset outside
  · exact original173_frame_run M (t.states 173) (t.states 174) (t.step (173 : Fin 290)) q offset outside
  · exact original174_frame_run M (t.states 174) (t.states 175) (t.step (174 : Fin 290)) q offset outside
  · exact original175_frame_run M (t.states 175) (t.states 176) (t.step (175 : Fin 290)) q offset outside
  · exact original176_frame_run M (t.states 176) (t.states 177) (t.step (176 : Fin 290)) q offset outside
  · exact original177_frame_run M (t.states 177) (t.states 178) (t.step (177 : Fin 290)) q offset outside
  · exact original178_frame_run M (t.states 178) (t.states 179) (t.step (178 : Fin 290)) q offset outside
  · exact original179_frame_run M (t.states 179) (t.states 180) (t.step (179 : Fin 290)) q offset outside
  · exact original180_frame_run M (t.states 180) (t.states 181) (t.step (180 : Fin 290)) q offset outside
  · exact original181_frame_run M (t.states 181) (t.states 182) (t.step (181 : Fin 290)) q offset outside
  · exact original182_frame_run M (t.states 182) (t.states 183) (t.step (182 : Fin 290)) q offset outside
  · exact original183_frame_run M (t.states 183) (t.states 184) (t.step (183 : Fin 290)) q offset outside
  · exact original184_frame_run M (t.states 184) (t.states 185) (t.step (184 : Fin 290)) q offset outside
  · exact original185_frame_run M (t.states 185) (t.states 186) (t.step (185 : Fin 290)) q offset outside
  · exact original186_frame_run M (t.states 186) (t.states 187) (t.step (186 : Fin 290)) q offset outside
  · exact original187_frame_run M (t.states 187) (t.states 188) (t.step (187 : Fin 290)) q offset outside
  · exact original188_frame_run M (t.states 188) (t.states 189) (t.step (188 : Fin 290)) q offset outside
  · exact original189_frame_run M (t.states 189) (t.states 190) (t.step (189 : Fin 290)) q offset outside
  · exact original190_frame_run M (t.states 190) (t.states 191) (t.step (190 : Fin 290)) q offset outside
  · exact original191_frame_run M (t.states 191) (t.states 192) (t.step (191 : Fin 290)) q offset outside
  · exact original192_frame_run M (t.states 192) (t.states 193) (t.step (192 : Fin 290)) q offset outside
  · exact original193_frame_run M (t.states 193) (t.states 194) (t.step (193 : Fin 290)) q offset outside
  · exact original194_frame_run M (t.states 194) (t.states 195) (t.step (194 : Fin 290)) q offset outside
  · exact original195_frame_run M (t.states 195) (t.states 196) (t.step (195 : Fin 290)) q offset outside
  · exact original196_frame_run M (t.states 196) (t.states 197) (t.step (196 : Fin 290)) q offset outside
  · exact original197_frame_run M (t.states 197) (t.states 198) (t.step (197 : Fin 290)) q offset outside
  · exact original198_frame_run M (t.states 198) (t.states 199) (t.step (198 : Fin 290)) q offset outside
  · exact original199_frame_run M (t.states 199) (t.states 200) (t.step (199 : Fin 290)) q offset outside
  · exact original200_frame_run M (t.states 200) (t.states 201) (t.step (200 : Fin 290)) q offset outside
  · exact original201_frame_run M (t.states 201) (t.states 202) (t.step (201 : Fin 290)) q offset outside
  · exact original202_frame_run M (t.states 202) (t.states 203) (t.step (202 : Fin 290)) q offset outside
  · exact original203_frame_run M (t.states 203) (t.states 204) (t.step (203 : Fin 290)) q offset outside
  · exact original204_frame_run M (t.states 204) (t.states 205) (t.step (204 : Fin 290)) q offset outside
  · exact original205_frame_run M (t.states 205) (t.states 206) (t.step (205 : Fin 290)) q offset outside
  · exact original206_frame_run M (t.states 206) (t.states 207) (t.step (206 : Fin 290)) q offset outside
  · exact original207_frame_run M (t.states 207) (t.states 208) (t.step (207 : Fin 290)) q offset outside
  · exact original208_frame_run M (t.states 208) (t.states 209) (t.step (208 : Fin 290)) q offset outside
  · exact original209_frame_run M (t.states 209) (t.states 210) (t.step (209 : Fin 290)) q offset outside
  · exact original210_frame_run M (t.states 210) (t.states 211) (t.step (210 : Fin 290)) q offset outside
  · exact original211_frame_run M (t.states 211) (t.states 212) (t.step (211 : Fin 290)) q offset outside
  · exact original212_frame_run M (t.states 212) (t.states 213) (t.step (212 : Fin 290)) q offset outside
  · exact original213_frame_run M (t.states 213) (t.states 214) (t.step (213 : Fin 290)) q offset outside
  · exact original214_frame_run M (t.states 214) (t.states 215) (t.step (214 : Fin 290)) q offset outside
  · exact original215_frame_run M (t.states 215) (t.states 216) (t.step (215 : Fin 290)) q offset outside
  · exact original216_frame_run M (t.states 216) (t.states 217) (t.step (216 : Fin 290)) q offset outside
  · exact original217_frame_run M (t.states 217) (t.states 218) (t.step (217 : Fin 290)) q offset outside
  · exact original218_frame_run M (t.states 218) (t.states 219) (t.step (218 : Fin 290)) q offset outside
  · exact original219_frame_run M (t.states 219) (t.states 220) (t.step (219 : Fin 290)) q offset outside
  · exact original220_frame_run M (t.states 220) (t.states 221) (t.step (220 : Fin 290)) q offset outside
  · exact original221_frame_run M (t.states 221) (t.states 222) (t.step (221 : Fin 290)) q offset outside
  · exact original222_frame_run M (t.states 222) (t.states 223) (t.step (222 : Fin 290)) q offset outside
  · exact original223_frame_run M (t.states 223) (t.states 224) (t.step (223 : Fin 290)) q offset outside
  · exact original224_frame_run M (t.states 224) (t.states 225) (t.step (224 : Fin 290)) q offset outside
  · exact original225_frame_run M (t.states 225) (t.states 226) (t.step (225 : Fin 290)) q offset outside
  · exact original226_frame_run M (t.states 226) (t.states 227) (t.step (226 : Fin 290)) q offset outside
  · exact original227_frame_run M (t.states 227) (t.states 228) (t.step (227 : Fin 290)) q offset outside
  · exact original228_frame_run M (t.states 228) (t.states 229) (t.step (228 : Fin 290)) q offset outside
  · exact original229_frame_run M (t.states 229) (t.states 230) (t.step (229 : Fin 290)) q offset outside
  · exact original230_frame_run M (t.states 230) (t.states 231) (t.step (230 : Fin 290)) q offset outside
  · exact original231_frame_run M (t.states 231) (t.states 232) (t.step (231 : Fin 290)) q offset outside
  · exact original232_frame_run M (t.states 232) (t.states 233) (t.step (232 : Fin 290)) q offset outside
  · exact original233_frame_run M (t.states 233) (t.states 234) (t.step (233 : Fin 290)) q offset outside
  · exact original234_frame_run M (t.states 234) (t.states 235) (t.step (234 : Fin 290)) q offset outside
  · exact original235_frame_run M (t.states 235) (t.states 236) (t.step (235 : Fin 290)) q offset outside
  · exact original236_frame_run M (t.states 236) (t.states 237) (t.step (236 : Fin 290)) q offset outside
  · exact original237_frame_run M (t.states 237) (t.states 238) (t.step (237 : Fin 290)) q offset outside
  · exact original238_frame_run M (t.states 238) (t.states 239) (t.step (238 : Fin 290)) q offset outside
  · exact original239_frame_run M (t.states 239) (t.states 240) (t.step (239 : Fin 290)) q offset outside
  · exact original240_frame_run M (t.states 240) (t.states 241) (t.step (240 : Fin 290)) q offset outside
  · exact original241_frame_run M (t.states 241) (t.states 242) (t.step (241 : Fin 290)) q offset outside
  · exact original242_frame_run M (t.states 242) (t.states 243) (t.step (242 : Fin 290)) q offset outside
  · exact original243_frame_run M (t.states 243) (t.states 244) (t.step (243 : Fin 290)) q offset outside
  · exact original244_frame_run M (t.states 244) (t.states 245) (t.step (244 : Fin 290)) q offset outside
  · exact original245_frame_run M (t.states 245) (t.states 246) (t.step (245 : Fin 290)) q offset outside
  · exact original246_frame_run M (t.states 246) (t.states 247) (t.step (246 : Fin 290)) q offset outside
  · exact original247_frame_run M (t.states 247) (t.states 248) (t.step (247 : Fin 290)) q offset outside
  · exact original248_frame_run M (t.states 248) (t.states 249) (t.step (248 : Fin 290)) q offset outside
  · exact original249_frame_run M (t.states 249) (t.states 250) (t.step (249 : Fin 290)) q offset outside
  · exact original250_frame_run M (t.states 250) (t.states 251) (t.step (250 : Fin 290)) q offset outside
  · exact original251_frame_run M (t.states 251) (t.states 252) (t.step (251 : Fin 290)) q offset outside
  · exact original252_frame_run M (t.states 252) (t.states 253) (t.step (252 : Fin 290)) q offset outside
  · exact original253_frame_run M (t.states 253) (t.states 254) (t.step (253 : Fin 290)) q offset outside
  · exact original254_frame_run M (t.states 254) (t.states 255) (t.step (254 : Fin 290)) q offset outside
  · exact original255_frame_run M (t.states 255) (t.states 256) (t.step (255 : Fin 290)) q offset outside
  · exact original256_frame_run M (t.states 256) (t.states 257) (t.step (256 : Fin 290)) q offset outside
  · exact original257_frame_run M (t.states 257) (t.states 258) (t.step (257 : Fin 290)) q offset outside
  · exact original258_frame_run M (t.states 258) (t.states 259) (t.step (258 : Fin 290)) q offset outside
  · exact original259_frame_run M (t.states 259) (t.states 260) (t.step (259 : Fin 290)) q offset outside
  · exact original260_frame_run M (t.states 260) (t.states 261) (t.step (260 : Fin 290)) q offset outside
  · exact original261_frame_run M (t.states 261) (t.states 262) (t.step (261 : Fin 290)) q offset outside
  · exact original262_frame_run M (t.states 262) (t.states 263) (t.step (262 : Fin 290)) q offset outside
  · exact original263_frame_run M (t.states 263) (t.states 264) (t.step (263 : Fin 290)) q offset outside
  · exact original264_frame_run M (t.states 264) (t.states 265) (t.step (264 : Fin 290)) q offset outside
  · exact original265_frame_run M (t.states 265) (t.states 266) (t.step (265 : Fin 290)) q offset outside
  · exact original266_frame_run M (t.states 266) (t.states 267) (t.step (266 : Fin 290)) q offset outside
  · exact original267_frame_run M (t.states 267) (t.states 268) (t.step (267 : Fin 290)) q offset outside
  · exact original268_frame_run M (t.states 268) (t.states 269) (t.step (268 : Fin 290)) q offset outside
  · exact original269_frame_run M (t.states 269) (t.states 270) (t.step (269 : Fin 290)) q offset outside
  · exact original270_frame_run M (t.states 270) (t.states 271) (t.step (270 : Fin 290)) q offset outside
  · exact original271_frame_run M (t.states 271) (t.states 272) (t.step (271 : Fin 290)) q offset outside
  · exact original272_frame_run M (t.states 272) (t.states 273) (t.step (272 : Fin 290)) q offset outside
  · exact original273_frame_run M (t.states 273) (t.states 274) (t.step (273 : Fin 290)) q offset outside
  · exact original274_frame_run M (t.states 274) (t.states 275) (t.step (274 : Fin 290)) q offset outside
  · exact original275_frame_run M (t.states 275) (t.states 276) (t.step (275 : Fin 290)) q offset outside
  · exact original276_frame_run M (t.states 276) (t.states 277) (t.step (276 : Fin 290)) q offset outside
  · exact original277_frame_run M (t.states 277) (t.states 278) (t.step (277 : Fin 290)) q offset outside
  · exact original278_frame_run M (t.states 278) (t.states 279) (t.step (278 : Fin 290)) q offset outside
  · exact original279_frame_run M (t.states 279) (t.states 280) (t.step (279 : Fin 290)) q offset outside
  · exact original280_frame_run M (t.states 280) (t.states 281) (t.step (280 : Fin 290)) q offset outside
  · exact original281_frame_run M (t.states 281) (t.states 282) (t.step (281 : Fin 290)) q offset outside
  · exact original282_frame_run M (t.states 282) (t.states 283) (t.step (282 : Fin 290)) q offset outside
  · exact original283_frame_run M (t.states 283) (t.states 284) (t.step (283 : Fin 290)) q offset outside
  · exact original284_frame_run M (t.states 284) (t.states 285) (t.step (284 : Fin 290)) q offset outside
  · exact original285_frame_run M (t.states 285) (t.states 286) (t.step (285 : Fin 290)) q offset outside
  · exact original286_frame_run M (t.states 286) (t.states 287) (t.step (286 : Fin 290)) q offset outside
  · exact original287_frame_run M (t.states 287) (t.states 288) (t.step (287 : Fin 290)) q offset outside
  · exact original288_frame_run M (t.states 288) (t.states 289) (t.step (288 : Fin 290)) q offset outside
  · exact original289_frame_run M (t.states 289) (t.states 290) (t.step (289 : Fin 290)) q offset outside
#axiomsClean original_step_frame

theorem original_parameter0_untouched (j : Fin 290) : ("parameter0" : RegionName)≠originalDest j := by
  have mem : originalDest j ∈ originalDests := List.get_mem originalDests j
  have absent : ("parameter0" : RegionName)∉originalDests := by kernel_decide
  intro same
  exact absent (same ▸ mem)
#axiomsClean original_parameter0_untouched

theorem original_input0_untouched (j : Fin 290) : ("input0" : RegionName)≠originalDest j := by
  have mem : originalDest j ∈ originalDests := List.get_mem originalDests j
  have absent : ("input0" : RegionName)∉originalDests := by kernel_decide
  intro same
  exact absent (same ▸ mem)
#axiomsClean original_input0_untouched

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
