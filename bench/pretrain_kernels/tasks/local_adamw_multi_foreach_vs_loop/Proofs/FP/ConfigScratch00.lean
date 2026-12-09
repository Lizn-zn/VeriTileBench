import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ConfigChannelBounds

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

theorem scratch_slots_000 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vto_copy") ∧
    (512≤bounds "vmul") ∧
    (512≤bounds "vlerp") ∧
    (512≤bounds "vmul_1") ∧
    (512≤bounds "vaddcmul") ∧
    (512≤bounds "vsqrt") ∧
    (512≤bounds "vdiv") ∧
    (512≤bounds "vadd") ∧
    (512≤bounds "vaddcdiv") ∧
    (512≤bounds "vto_copy_1") ∧
    (512≤bounds "vmul_2") ∧
    (512≤bounds "vlerp_1") ∧
    (512≤bounds "vmul_3") ∧
    (512≤bounds "vaddcmul_1") ∧
    (512≤bounds "vsqrt_1") ∧
    (512≤bounds "vdiv_1") ∧
    (512≤bounds "vadd_1") ∧
    (512≤bounds "vaddcdiv_1") ∧
    (512≤bounds "vto_copy_2") ∧
    (512≤bounds "vmul_4") ∧
    (512≤bounds "vlerp_2") ∧
    (512≤bounds "vmul_5") ∧
    (512≤bounds "vaddcmul_2") ∧
    (512≤bounds "vsqrt_2") ∧
    (512≤bounds "vdiv_2") ∧
    (512≤bounds "vadd_2") ∧
    (512≤bounds "vaddcdiv_2") ∧
    (512≤bounds "vto_copy_3") ∧
    (512≤bounds "vmul_6") ∧
    (512≤bounds "vlerp_3") ∧
    (512≤bounds "vmul_7") ∧
    (512≤bounds "vaddcmul_3") :=
  ⟨scratch_capacity vals bounds bounded (0 : Fin 578),
    scratch_capacity vals bounds bounded (1 : Fin 578),
    scratch_capacity vals bounds bounded (2 : Fin 578),
    scratch_capacity vals bounds bounded (3 : Fin 578),
    scratch_capacity vals bounds bounded (4 : Fin 578),
    scratch_capacity vals bounds bounded (5 : Fin 578),
    scratch_capacity vals bounds bounded (6 : Fin 578),
    scratch_capacity vals bounds bounded (7 : Fin 578),
    scratch_capacity vals bounds bounded (8 : Fin 578),
    scratch_capacity vals bounds bounded (9 : Fin 578),
    scratch_capacity vals bounds bounded (10 : Fin 578),
    scratch_capacity vals bounds bounded (11 : Fin 578),
    scratch_capacity vals bounds bounded (12 : Fin 578),
    scratch_capacity vals bounds bounded (13 : Fin 578),
    scratch_capacity vals bounds bounded (14 : Fin 578),
    scratch_capacity vals bounds bounded (15 : Fin 578),
    scratch_capacity vals bounds bounded (16 : Fin 578),
    scratch_capacity vals bounds bounded (17 : Fin 578),
    scratch_capacity vals bounds bounded (18 : Fin 578),
    scratch_capacity vals bounds bounded (19 : Fin 578),
    scratch_capacity vals bounds bounded (20 : Fin 578),
    scratch_capacity vals bounds bounded (21 : Fin 578),
    scratch_capacity vals bounds bounded (22 : Fin 578),
    scratch_capacity vals bounds bounded (23 : Fin 578),
    scratch_capacity vals bounds bounded (24 : Fin 578),
    scratch_capacity vals bounds bounded (25 : Fin 578),
    scratch_capacity vals bounds bounded (26 : Fin 578),
    scratch_capacity vals bounds bounded (27 : Fin 578),
    scratch_capacity vals bounds bounded (28 : Fin 578),
    scratch_capacity vals bounds bounded (29 : Fin 578),
    scratch_capacity vals bounds bounded (30 : Fin 578),
    scratch_capacity vals bounds bounded (31 : Fin 578)⟩

#axiomsClean scratch_slots_000

theorem scratch_slots_032 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vsqrt_3") ∧
    (512≤bounds "vdiv_3") ∧
    (512≤bounds "vadd_3") ∧
    (512≤bounds "vaddcdiv_3") ∧
    (512≤bounds "vto_copy_4") ∧
    (512≤bounds "vmul_8") ∧
    (512≤bounds "vlerp_4") ∧
    (512≤bounds "vmul_9") ∧
    (512≤bounds "vaddcmul_4") ∧
    (512≤bounds "vsqrt_4") ∧
    (512≤bounds "vdiv_4") ∧
    (512≤bounds "vadd_4") ∧
    (512≤bounds "vaddcdiv_4") ∧
    (512≤bounds "vto_copy_5") ∧
    (512≤bounds "vmul_10") ∧
    (512≤bounds "vlerp_5") ∧
    (512≤bounds "vmul_11") ∧
    (512≤bounds "vaddcmul_5") ∧
    (512≤bounds "vsqrt_5") ∧
    (512≤bounds "vdiv_5") ∧
    (512≤bounds "vadd_5") ∧
    (512≤bounds "vaddcdiv_5") ∧
    (512≤bounds "vto_copy_6") ∧
    (512≤bounds "vmul_12") ∧
    (512≤bounds "vlerp_6") ∧
    (512≤bounds "vmul_13") ∧
    (512≤bounds "vaddcmul_6") ∧
    (512≤bounds "vsqrt_6") ∧
    (512≤bounds "vdiv_6") ∧
    (512≤bounds "vadd_6") ∧
    (512≤bounds "vaddcdiv_6") ∧
    (512≤bounds "vto_copy_7") :=
  ⟨scratch_capacity vals bounds bounded (32 : Fin 578),
    scratch_capacity vals bounds bounded (33 : Fin 578),
    scratch_capacity vals bounds bounded (34 : Fin 578),
    scratch_capacity vals bounds bounded (35 : Fin 578),
    scratch_capacity vals bounds bounded (36 : Fin 578),
    scratch_capacity vals bounds bounded (37 : Fin 578),
    scratch_capacity vals bounds bounded (38 : Fin 578),
    scratch_capacity vals bounds bounded (39 : Fin 578),
    scratch_capacity vals bounds bounded (40 : Fin 578),
    scratch_capacity vals bounds bounded (41 : Fin 578),
    scratch_capacity vals bounds bounded (42 : Fin 578),
    scratch_capacity vals bounds bounded (43 : Fin 578),
    scratch_capacity vals bounds bounded (44 : Fin 578),
    scratch_capacity vals bounds bounded (45 : Fin 578),
    scratch_capacity vals bounds bounded (46 : Fin 578),
    scratch_capacity vals bounds bounded (47 : Fin 578),
    scratch_capacity vals bounds bounded (48 : Fin 578),
    scratch_capacity vals bounds bounded (49 : Fin 578),
    scratch_capacity vals bounds bounded (50 : Fin 578),
    scratch_capacity vals bounds bounded (51 : Fin 578),
    scratch_capacity vals bounds bounded (52 : Fin 578),
    scratch_capacity vals bounds bounded (53 : Fin 578),
    scratch_capacity vals bounds bounded (54 : Fin 578),
    scratch_capacity vals bounds bounded (55 : Fin 578),
    scratch_capacity vals bounds bounded (56 : Fin 578),
    scratch_capacity vals bounds bounded (57 : Fin 578),
    scratch_capacity vals bounds bounded (58 : Fin 578),
    scratch_capacity vals bounds bounded (59 : Fin 578),
    scratch_capacity vals bounds bounded (60 : Fin 578),
    scratch_capacity vals bounds bounded (61 : Fin 578),
    scratch_capacity vals bounds bounded (62 : Fin 578),
    scratch_capacity vals bounds bounded (63 : Fin 578)⟩

#axiomsClean scratch_slots_032

theorem scratch_slots_064 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vmul_14") ∧
    (512≤bounds "vlerp_7") ∧
    (512≤bounds "vmul_15") ∧
    (512≤bounds "vaddcmul_7") ∧
    (512≤bounds "vsqrt_7") ∧
    (512≤bounds "vdiv_7") ∧
    (512≤bounds "vadd_7") ∧
    (512≤bounds "vaddcdiv_7") ∧
    (512≤bounds "vto_copy_8") ∧
    (512≤bounds "vmul_16") ∧
    (512≤bounds "vlerp_8") ∧
    (512≤bounds "vmul_17") ∧
    (512≤bounds "vaddcmul_8") ∧
    (512≤bounds "vsqrt_8") ∧
    (512≤bounds "vdiv_8") ∧
    (512≤bounds "vadd_8") ∧
    (512≤bounds "vaddcdiv_8") ∧
    (512≤bounds "vto_copy_9") ∧
    (512≤bounds "vmul_18") ∧
    (512≤bounds "vlerp_9") ∧
    (512≤bounds "vmul_19") ∧
    (512≤bounds "vaddcmul_9") ∧
    (512≤bounds "vsqrt_9") ∧
    (512≤bounds "vdiv_9") ∧
    (512≤bounds "vadd_9") ∧
    (512≤bounds "vaddcdiv_9") ∧
    (512≤bounds "vto_copy_10") ∧
    (512≤bounds "vmul_20") ∧
    (512≤bounds "vlerp_10") ∧
    (512≤bounds "vmul_21") ∧
    (512≤bounds "vaddcmul_10") ∧
    (512≤bounds "vsqrt_10") :=
  ⟨scratch_capacity vals bounds bounded (64 : Fin 578),
    scratch_capacity vals bounds bounded (65 : Fin 578),
    scratch_capacity vals bounds bounded (66 : Fin 578),
    scratch_capacity vals bounds bounded (67 : Fin 578),
    scratch_capacity vals bounds bounded (68 : Fin 578),
    scratch_capacity vals bounds bounded (69 : Fin 578),
    scratch_capacity vals bounds bounded (70 : Fin 578),
    scratch_capacity vals bounds bounded (71 : Fin 578),
    scratch_capacity vals bounds bounded (72 : Fin 578),
    scratch_capacity vals bounds bounded (73 : Fin 578),
    scratch_capacity vals bounds bounded (74 : Fin 578),
    scratch_capacity vals bounds bounded (75 : Fin 578),
    scratch_capacity vals bounds bounded (76 : Fin 578),
    scratch_capacity vals bounds bounded (77 : Fin 578),
    scratch_capacity vals bounds bounded (78 : Fin 578),
    scratch_capacity vals bounds bounded (79 : Fin 578),
    scratch_capacity vals bounds bounded (80 : Fin 578),
    scratch_capacity vals bounds bounded (81 : Fin 578),
    scratch_capacity vals bounds bounded (82 : Fin 578),
    scratch_capacity vals bounds bounded (83 : Fin 578),
    scratch_capacity vals bounds bounded (84 : Fin 578),
    scratch_capacity vals bounds bounded (85 : Fin 578),
    scratch_capacity vals bounds bounded (86 : Fin 578),
    scratch_capacity vals bounds bounded (87 : Fin 578),
    scratch_capacity vals bounds bounded (88 : Fin 578),
    scratch_capacity vals bounds bounded (89 : Fin 578),
    scratch_capacity vals bounds bounded (90 : Fin 578),
    scratch_capacity vals bounds bounded (91 : Fin 578),
    scratch_capacity vals bounds bounded (92 : Fin 578),
    scratch_capacity vals bounds bounded (93 : Fin 578),
    scratch_capacity vals bounds bounded (94 : Fin 578),
    scratch_capacity vals bounds bounded (95 : Fin 578)⟩

#axiomsClean scratch_slots_064

theorem scratch_slots_096 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vdiv_10") ∧
    (512≤bounds "vadd_10") ∧
    (512≤bounds "vaddcdiv_10") ∧
    (512≤bounds "vto_copy_11") ∧
    (512≤bounds "vmul_22") ∧
    (512≤bounds "vlerp_11") ∧
    (512≤bounds "vmul_23") ∧
    (512≤bounds "vaddcmul_11") ∧
    (512≤bounds "vsqrt_11") ∧
    (512≤bounds "vdiv_11") ∧
    (512≤bounds "vadd_11") ∧
    (512≤bounds "vaddcdiv_11") ∧
    (512≤bounds "vto_copy_12") ∧
    (512≤bounds "vmul_24") ∧
    (512≤bounds "vlerp_12") ∧
    (512≤bounds "vmul_25") ∧
    (512≤bounds "vaddcmul_12") ∧
    (512≤bounds "vsqrt_12") ∧
    (512≤bounds "vdiv_12") ∧
    (512≤bounds "vadd_12") ∧
    (512≤bounds "vaddcdiv_12") ∧
    (512≤bounds "vto_copy_13") ∧
    (512≤bounds "vmul_26") ∧
    (512≤bounds "vlerp_13") ∧
    (512≤bounds "vmul_27") ∧
    (512≤bounds "vaddcmul_13") ∧
    (512≤bounds "vsqrt_13") ∧
    (512≤bounds "vdiv_13") ∧
    (512≤bounds "vadd_13") ∧
    (512≤bounds "vaddcdiv_13") ∧
    (512≤bounds "vto_copy_14") ∧
    (512≤bounds "vmul_28") :=
  ⟨scratch_capacity vals bounds bounded (96 : Fin 578),
    scratch_capacity vals bounds bounded (97 : Fin 578),
    scratch_capacity vals bounds bounded (98 : Fin 578),
    scratch_capacity vals bounds bounded (99 : Fin 578),
    scratch_capacity vals bounds bounded (100 : Fin 578),
    scratch_capacity vals bounds bounded (101 : Fin 578),
    scratch_capacity vals bounds bounded (102 : Fin 578),
    scratch_capacity vals bounds bounded (103 : Fin 578),
    scratch_capacity vals bounds bounded (104 : Fin 578),
    scratch_capacity vals bounds bounded (105 : Fin 578),
    scratch_capacity vals bounds bounded (106 : Fin 578),
    scratch_capacity vals bounds bounded (107 : Fin 578),
    scratch_capacity vals bounds bounded (108 : Fin 578),
    scratch_capacity vals bounds bounded (109 : Fin 578),
    scratch_capacity vals bounds bounded (110 : Fin 578),
    scratch_capacity vals bounds bounded (111 : Fin 578),
    scratch_capacity vals bounds bounded (112 : Fin 578),
    scratch_capacity vals bounds bounded (113 : Fin 578),
    scratch_capacity vals bounds bounded (114 : Fin 578),
    scratch_capacity vals bounds bounded (115 : Fin 578),
    scratch_capacity vals bounds bounded (116 : Fin 578),
    scratch_capacity vals bounds bounded (117 : Fin 578),
    scratch_capacity vals bounds bounded (118 : Fin 578),
    scratch_capacity vals bounds bounded (119 : Fin 578),
    scratch_capacity vals bounds bounded (120 : Fin 578),
    scratch_capacity vals bounds bounded (121 : Fin 578),
    scratch_capacity vals bounds bounded (122 : Fin 578),
    scratch_capacity vals bounds bounded (123 : Fin 578),
    scratch_capacity vals bounds bounded (124 : Fin 578),
    scratch_capacity vals bounds bounded (125 : Fin 578),
    scratch_capacity vals bounds bounded (126 : Fin 578),
    scratch_capacity vals bounds bounded (127 : Fin 578)⟩

#axiomsClean scratch_slots_096

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
