import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ConfigChannelBounds

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

theorem scratch_slots_128 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vlerp_14") ∧
    (512≤bounds "vmul_29") ∧
    (512≤bounds "vaddcmul_14") ∧
    (512≤bounds "vsqrt_14") ∧
    (512≤bounds "vdiv_14") ∧
    (512≤bounds "vadd_14") ∧
    (512≤bounds "vaddcdiv_14") ∧
    (512≤bounds "vto_copy_15") ∧
    (512≤bounds "vmul_30") ∧
    (512≤bounds "vlerp_15") ∧
    (512≤bounds "vmul_31") ∧
    (512≤bounds "vaddcmul_15") ∧
    (512≤bounds "vsqrt_15") ∧
    (512≤bounds "vdiv_15") ∧
    (512≤bounds "vadd_15") ∧
    (512≤bounds "vaddcdiv_15") ∧
    (512≤bounds "vto_copy_16") ∧
    (512≤bounds "vmul_32") ∧
    (512≤bounds "vlerp_16") ∧
    (512≤bounds "vmul_33") ∧
    (512≤bounds "vaddcmul_16") ∧
    (512≤bounds "vsqrt_16") ∧
    (512≤bounds "vdiv_16") ∧
    (512≤bounds "vadd_16") ∧
    (512≤bounds "vaddcdiv_16") ∧
    (512≤bounds "vto_copy_17") ∧
    (512≤bounds "vmul_34") ∧
    (512≤bounds "vlerp_17") ∧
    (512≤bounds "vmul_35") ∧
    (512≤bounds "vaddcmul_17") ∧
    (512≤bounds "vsqrt_17") ∧
    (512≤bounds "vdiv_17") :=
  ⟨scratch_capacity vals bounds bounded (128 : Fin 578),
    scratch_capacity vals bounds bounded (129 : Fin 578),
    scratch_capacity vals bounds bounded (130 : Fin 578),
    scratch_capacity vals bounds bounded (131 : Fin 578),
    scratch_capacity vals bounds bounded (132 : Fin 578),
    scratch_capacity vals bounds bounded (133 : Fin 578),
    scratch_capacity vals bounds bounded (134 : Fin 578),
    scratch_capacity vals bounds bounded (135 : Fin 578),
    scratch_capacity vals bounds bounded (136 : Fin 578),
    scratch_capacity vals bounds bounded (137 : Fin 578),
    scratch_capacity vals bounds bounded (138 : Fin 578),
    scratch_capacity vals bounds bounded (139 : Fin 578),
    scratch_capacity vals bounds bounded (140 : Fin 578),
    scratch_capacity vals bounds bounded (141 : Fin 578),
    scratch_capacity vals bounds bounded (142 : Fin 578),
    scratch_capacity vals bounds bounded (143 : Fin 578),
    scratch_capacity vals bounds bounded (144 : Fin 578),
    scratch_capacity vals bounds bounded (145 : Fin 578),
    scratch_capacity vals bounds bounded (146 : Fin 578),
    scratch_capacity vals bounds bounded (147 : Fin 578),
    scratch_capacity vals bounds bounded (148 : Fin 578),
    scratch_capacity vals bounds bounded (149 : Fin 578),
    scratch_capacity vals bounds bounded (150 : Fin 578),
    scratch_capacity vals bounds bounded (151 : Fin 578),
    scratch_capacity vals bounds bounded (152 : Fin 578),
    scratch_capacity vals bounds bounded (153 : Fin 578),
    scratch_capacity vals bounds bounded (154 : Fin 578),
    scratch_capacity vals bounds bounded (155 : Fin 578),
    scratch_capacity vals bounds bounded (156 : Fin 578),
    scratch_capacity vals bounds bounded (157 : Fin 578),
    scratch_capacity vals bounds bounded (158 : Fin 578),
    scratch_capacity vals bounds bounded (159 : Fin 578)⟩

#axiomsClean scratch_slots_128

theorem scratch_slots_160 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vadd_17") ∧
    (512≤bounds "vaddcdiv_17") ∧
    (512≤bounds "vto_copy_18") ∧
    (512≤bounds "vmul_36") ∧
    (512≤bounds "vlerp_18") ∧
    (512≤bounds "vmul_37") ∧
    (512≤bounds "vaddcmul_18") ∧
    (512≤bounds "vsqrt_18") ∧
    (512≤bounds "vdiv_18") ∧
    (512≤bounds "vadd_18") ∧
    (512≤bounds "vaddcdiv_18") ∧
    (512≤bounds "vto_copy_19") ∧
    (512≤bounds "vmul_38") ∧
    (512≤bounds "vlerp_19") ∧
    (512≤bounds "vmul_39") ∧
    (512≤bounds "vaddcmul_19") ∧
    (512≤bounds "vsqrt_19") ∧
    (512≤bounds "vdiv_19") ∧
    (512≤bounds "vadd_19") ∧
    (512≤bounds "vaddcdiv_19") ∧
    (512≤bounds "vto_copy_20") ∧
    (512≤bounds "vmul_40") ∧
    (512≤bounds "vlerp_20") ∧
    (512≤bounds "vmul_41") ∧
    (512≤bounds "vaddcmul_20") ∧
    (512≤bounds "vsqrt_20") ∧
    (512≤bounds "vdiv_20") ∧
    (512≤bounds "vadd_20") ∧
    (512≤bounds "vaddcdiv_20") ∧
    (512≤bounds "vto_copy_21") ∧
    (512≤bounds "vmul_42") ∧
    (512≤bounds "vlerp_21") :=
  ⟨scratch_capacity vals bounds bounded (160 : Fin 578),
    scratch_capacity vals bounds bounded (161 : Fin 578),
    scratch_capacity vals bounds bounded (162 : Fin 578),
    scratch_capacity vals bounds bounded (163 : Fin 578),
    scratch_capacity vals bounds bounded (164 : Fin 578),
    scratch_capacity vals bounds bounded (165 : Fin 578),
    scratch_capacity vals bounds bounded (166 : Fin 578),
    scratch_capacity vals bounds bounded (167 : Fin 578),
    scratch_capacity vals bounds bounded (168 : Fin 578),
    scratch_capacity vals bounds bounded (169 : Fin 578),
    scratch_capacity vals bounds bounded (170 : Fin 578),
    scratch_capacity vals bounds bounded (171 : Fin 578),
    scratch_capacity vals bounds bounded (172 : Fin 578),
    scratch_capacity vals bounds bounded (173 : Fin 578),
    scratch_capacity vals bounds bounded (174 : Fin 578),
    scratch_capacity vals bounds bounded (175 : Fin 578),
    scratch_capacity vals bounds bounded (176 : Fin 578),
    scratch_capacity vals bounds bounded (177 : Fin 578),
    scratch_capacity vals bounds bounded (178 : Fin 578),
    scratch_capacity vals bounds bounded (179 : Fin 578),
    scratch_capacity vals bounds bounded (180 : Fin 578),
    scratch_capacity vals bounds bounded (181 : Fin 578),
    scratch_capacity vals bounds bounded (182 : Fin 578),
    scratch_capacity vals bounds bounded (183 : Fin 578),
    scratch_capacity vals bounds bounded (184 : Fin 578),
    scratch_capacity vals bounds bounded (185 : Fin 578),
    scratch_capacity vals bounds bounded (186 : Fin 578),
    scratch_capacity vals bounds bounded (187 : Fin 578),
    scratch_capacity vals bounds bounded (188 : Fin 578),
    scratch_capacity vals bounds bounded (189 : Fin 578),
    scratch_capacity vals bounds bounded (190 : Fin 578),
    scratch_capacity vals bounds bounded (191 : Fin 578)⟩

#axiomsClean scratch_slots_160

theorem scratch_slots_192 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vmul_43") ∧
    (512≤bounds "vaddcmul_21") ∧
    (512≤bounds "vsqrt_21") ∧
    (512≤bounds "vdiv_21") ∧
    (512≤bounds "vadd_21") ∧
    (512≤bounds "vaddcdiv_21") ∧
    (512≤bounds "vto_copy_22") ∧
    (512≤bounds "vmul_44") ∧
    (512≤bounds "vlerp_22") ∧
    (512≤bounds "vmul_45") ∧
    (512≤bounds "vaddcmul_22") ∧
    (512≤bounds "vsqrt_22") ∧
    (512≤bounds "vdiv_22") ∧
    (512≤bounds "vadd_22") ∧
    (512≤bounds "vaddcdiv_22") ∧
    (512≤bounds "vto_copy_23") ∧
    (512≤bounds "vmul_46") ∧
    (512≤bounds "vlerp_23") ∧
    (512≤bounds "vmul_47") ∧
    (512≤bounds "vaddcmul_23") ∧
    (512≤bounds "vsqrt_23") ∧
    (512≤bounds "vdiv_23") ∧
    (512≤bounds "vadd_23") ∧
    (512≤bounds "vaddcdiv_23") ∧
    (512≤bounds "vto_copy_24") ∧
    (512≤bounds "vmul_48") ∧
    (512≤bounds "vlerp_24") ∧
    (512≤bounds "vmul_49") ∧
    (512≤bounds "vaddcmul_24") ∧
    (512≤bounds "vsqrt_24") ∧
    (512≤bounds "vdiv_24") ∧
    (512≤bounds "vadd_24") :=
  ⟨scratch_capacity vals bounds bounded (192 : Fin 578),
    scratch_capacity vals bounds bounded (193 : Fin 578),
    scratch_capacity vals bounds bounded (194 : Fin 578),
    scratch_capacity vals bounds bounded (195 : Fin 578),
    scratch_capacity vals bounds bounded (196 : Fin 578),
    scratch_capacity vals bounds bounded (197 : Fin 578),
    scratch_capacity vals bounds bounded (198 : Fin 578),
    scratch_capacity vals bounds bounded (199 : Fin 578),
    scratch_capacity vals bounds bounded (200 : Fin 578),
    scratch_capacity vals bounds bounded (201 : Fin 578),
    scratch_capacity vals bounds bounded (202 : Fin 578),
    scratch_capacity vals bounds bounded (203 : Fin 578),
    scratch_capacity vals bounds bounded (204 : Fin 578),
    scratch_capacity vals bounds bounded (205 : Fin 578),
    scratch_capacity vals bounds bounded (206 : Fin 578),
    scratch_capacity vals bounds bounded (207 : Fin 578),
    scratch_capacity vals bounds bounded (208 : Fin 578),
    scratch_capacity vals bounds bounded (209 : Fin 578),
    scratch_capacity vals bounds bounded (210 : Fin 578),
    scratch_capacity vals bounds bounded (211 : Fin 578),
    scratch_capacity vals bounds bounded (212 : Fin 578),
    scratch_capacity vals bounds bounded (213 : Fin 578),
    scratch_capacity vals bounds bounded (214 : Fin 578),
    scratch_capacity vals bounds bounded (215 : Fin 578),
    scratch_capacity vals bounds bounded (216 : Fin 578),
    scratch_capacity vals bounds bounded (217 : Fin 578),
    scratch_capacity vals bounds bounded (218 : Fin 578),
    scratch_capacity vals bounds bounded (219 : Fin 578),
    scratch_capacity vals bounds bounded (220 : Fin 578),
    scratch_capacity vals bounds bounded (221 : Fin 578),
    scratch_capacity vals bounds bounded (222 : Fin 578),
    scratch_capacity vals bounds bounded (223 : Fin 578)⟩

#axiomsClean scratch_slots_192

theorem scratch_slots_224 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vaddcdiv_24") ∧
    (512≤bounds "vto_copy_25") ∧
    (512≤bounds "vmul_50") ∧
    (512≤bounds "vlerp_25") ∧
    (512≤bounds "vmul_51") ∧
    (512≤bounds "vaddcmul_25") ∧
    (512≤bounds "vsqrt_25") ∧
    (512≤bounds "vdiv_25") ∧
    (512≤bounds "vadd_25") ∧
    (512≤bounds "vaddcdiv_25") ∧
    (512≤bounds "vto_copy_26") ∧
    (512≤bounds "vmul_52") ∧
    (512≤bounds "vlerp_26") ∧
    (512≤bounds "vmul_53") ∧
    (512≤bounds "vaddcmul_26") ∧
    (512≤bounds "vsqrt_26") ∧
    (512≤bounds "vdiv_26") ∧
    (512≤bounds "vadd_26") ∧
    (512≤bounds "vaddcdiv_26") ∧
    (512≤bounds "vto_copy_27") ∧
    (512≤bounds "vmul_54") ∧
    (512≤bounds "vlerp_27") ∧
    (512≤bounds "vmul_55") ∧
    (512≤bounds "vaddcmul_27") ∧
    (512≤bounds "vsqrt_27") ∧
    (512≤bounds "vdiv_27") ∧
    (512≤bounds "vadd_27") ∧
    (512≤bounds "vaddcdiv_27") ∧
    (512≤bounds "vto_copy_28") ∧
    (512≤bounds "vmul_56") ∧
    (512≤bounds "vlerp_28") ∧
    (512≤bounds "vmul_57") :=
  ⟨scratch_capacity vals bounds bounded (224 : Fin 578),
    scratch_capacity vals bounds bounded (225 : Fin 578),
    scratch_capacity vals bounds bounded (226 : Fin 578),
    scratch_capacity vals bounds bounded (227 : Fin 578),
    scratch_capacity vals bounds bounded (228 : Fin 578),
    scratch_capacity vals bounds bounded (229 : Fin 578),
    scratch_capacity vals bounds bounded (230 : Fin 578),
    scratch_capacity vals bounds bounded (231 : Fin 578),
    scratch_capacity vals bounds bounded (232 : Fin 578),
    scratch_capacity vals bounds bounded (233 : Fin 578),
    scratch_capacity vals bounds bounded (234 : Fin 578),
    scratch_capacity vals bounds bounded (235 : Fin 578),
    scratch_capacity vals bounds bounded (236 : Fin 578),
    scratch_capacity vals bounds bounded (237 : Fin 578),
    scratch_capacity vals bounds bounded (238 : Fin 578),
    scratch_capacity vals bounds bounded (239 : Fin 578),
    scratch_capacity vals bounds bounded (240 : Fin 578),
    scratch_capacity vals bounds bounded (241 : Fin 578),
    scratch_capacity vals bounds bounded (242 : Fin 578),
    scratch_capacity vals bounds bounded (243 : Fin 578),
    scratch_capacity vals bounds bounded (244 : Fin 578),
    scratch_capacity vals bounds bounded (245 : Fin 578),
    scratch_capacity vals bounds bounded (246 : Fin 578),
    scratch_capacity vals bounds bounded (247 : Fin 578),
    scratch_capacity vals bounds bounded (248 : Fin 578),
    scratch_capacity vals bounds bounded (249 : Fin 578),
    scratch_capacity vals bounds bounded (250 : Fin 578),
    scratch_capacity vals bounds bounded (251 : Fin 578),
    scratch_capacity vals bounds bounded (252 : Fin 578),
    scratch_capacity vals bounds bounded (253 : Fin 578),
    scratch_capacity vals bounds bounded (254 : Fin 578),
    scratch_capacity vals bounds bounded (255 : Fin 578)⟩

#axiomsClean scratch_slots_224

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
