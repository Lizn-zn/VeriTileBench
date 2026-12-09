import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ConfigChannelBounds

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

theorem scratch_slots_256 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "vaddcmul_28") ∧
    (512≤bounds "vsqrt_28") ∧
    (512≤bounds "vdiv_28") ∧
    (512≤bounds "vadd_28") ∧
    (512≤bounds "vaddcdiv_28") ∧
    (512≤bounds "vto_copy_29") ∧
    (512≤bounds "vmul_58") ∧
    (512≤bounds "vlerp_29") ∧
    (512≤bounds "vmul_59") ∧
    (512≤bounds "vaddcmul_29") ∧
    (512≤bounds "vsqrt_29") ∧
    (512≤bounds "vdiv_29") ∧
    (512≤bounds "vadd_29") ∧
    (512≤bounds "vaddcdiv_29") ∧
    (512≤bounds "vto_copy_30") ∧
    (512≤bounds "vmul_60") ∧
    (512≤bounds "vlerp_30") ∧
    (512≤bounds "vmul_61") ∧
    (512≤bounds "vaddcmul_30") ∧
    (512≤bounds "vsqrt_30") ∧
    (512≤bounds "vdiv_30") ∧
    (512≤bounds "vadd_30") ∧
    (512≤bounds "vaddcdiv_30") ∧
    (512≤bounds "vto_copy_31") ∧
    (512≤bounds "vmul_62") ∧
    (512≤bounds "vlerp_31") ∧
    (512≤bounds "vmul_63") ∧
    (512≤bounds "vaddcmul_31") ∧
    (512≤bounds "vsqrt_31") ∧
    (512≤bounds "vdiv_31") ∧
    (512≤bounds "vadd_31") ∧
    (512≤bounds "vaddcdiv_31") :=
  ⟨scratch_capacity vals bounds bounded (256 : Fin 578),
    scratch_capacity vals bounds bounded (257 : Fin 578),
    scratch_capacity vals bounds bounded (258 : Fin 578),
    scratch_capacity vals bounds bounded (259 : Fin 578),
    scratch_capacity vals bounds bounded (260 : Fin 578),
    scratch_capacity vals bounds bounded (261 : Fin 578),
    scratch_capacity vals bounds bounded (262 : Fin 578),
    scratch_capacity vals bounds bounded (263 : Fin 578),
    scratch_capacity vals bounds bounded (264 : Fin 578),
    scratch_capacity vals bounds bounded (265 : Fin 578),
    scratch_capacity vals bounds bounded (266 : Fin 578),
    scratch_capacity vals bounds bounded (267 : Fin 578),
    scratch_capacity vals bounds bounded (268 : Fin 578),
    scratch_capacity vals bounds bounded (269 : Fin 578),
    scratch_capacity vals bounds bounded (270 : Fin 578),
    scratch_capacity vals bounds bounded (271 : Fin 578),
    scratch_capacity vals bounds bounded (272 : Fin 578),
    scratch_capacity vals bounds bounded (273 : Fin 578),
    scratch_capacity vals bounds bounded (274 : Fin 578),
    scratch_capacity vals bounds bounded (275 : Fin 578),
    scratch_capacity vals bounds bounded (276 : Fin 578),
    scratch_capacity vals bounds bounded (277 : Fin 578),
    scratch_capacity vals bounds bounded (278 : Fin 578),
    scratch_capacity vals bounds bounded (279 : Fin 578),
    scratch_capacity vals bounds bounded (280 : Fin 578),
    scratch_capacity vals bounds bounded (281 : Fin 578),
    scratch_capacity vals bounds bounded (282 : Fin 578),
    scratch_capacity vals bounds bounded (283 : Fin 578),
    scratch_capacity vals bounds bounded (284 : Fin 578),
    scratch_capacity vals bounds bounded (285 : Fin 578),
    scratch_capacity vals bounds bounded (286 : Fin 578),
    scratch_capacity vals bounds bounded (287 : Fin 578)⟩

#axiomsClean scratch_slots_256

theorem scratch_slots_288 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (16384≤bounds "vstack") ∧
    (512≤bounds "candidate_vto_copy") ∧
    (512≤bounds "candidate_vto_copy_1") ∧
    (512≤bounds "candidate_vto_copy_2") ∧
    (512≤bounds "candidate_vto_copy_3") ∧
    (512≤bounds "candidate_vto_copy_4") ∧
    (512≤bounds "candidate_vto_copy_5") ∧
    (512≤bounds "candidate_vto_copy_6") ∧
    (512≤bounds "candidate_vto_copy_7") ∧
    (512≤bounds "candidate_vto_copy_8") ∧
    (512≤bounds "candidate_vto_copy_9") ∧
    (512≤bounds "candidate_vto_copy_10") ∧
    (512≤bounds "candidate_vto_copy_11") ∧
    (512≤bounds "candidate_vto_copy_12") ∧
    (512≤bounds "candidate_vto_copy_13") ∧
    (512≤bounds "candidate_vto_copy_14") ∧
    (512≤bounds "candidate_vto_copy_15") ∧
    (512≤bounds "candidate_vto_copy_16") ∧
    (512≤bounds "candidate_vto_copy_17") ∧
    (512≤bounds "candidate_vto_copy_18") ∧
    (512≤bounds "candidate_vto_copy_19") ∧
    (512≤bounds "candidate_vto_copy_20") ∧
    (512≤bounds "candidate_vto_copy_21") ∧
    (512≤bounds "candidate_vto_copy_22") ∧
    (512≤bounds "candidate_vto_copy_23") ∧
    (512≤bounds "candidate_vto_copy_24") ∧
    (512≤bounds "candidate_vto_copy_25") ∧
    (512≤bounds "candidate_vto_copy_26") ∧
    (512≤bounds "candidate_vto_copy_27") ∧
    (512≤bounds "candidate_vto_copy_28") ∧
    (512≤bounds "candidate_vto_copy_29") ∧
    (512≤bounds "candidate_vto_copy_30") :=
  ⟨scratch_capacity vals bounds bounded (288 : Fin 578),
    scratch_capacity vals bounds bounded (289 : Fin 578),
    scratch_capacity vals bounds bounded (290 : Fin 578),
    scratch_capacity vals bounds bounded (291 : Fin 578),
    scratch_capacity vals bounds bounded (292 : Fin 578),
    scratch_capacity vals bounds bounded (293 : Fin 578),
    scratch_capacity vals bounds bounded (294 : Fin 578),
    scratch_capacity vals bounds bounded (295 : Fin 578),
    scratch_capacity vals bounds bounded (296 : Fin 578),
    scratch_capacity vals bounds bounded (297 : Fin 578),
    scratch_capacity vals bounds bounded (298 : Fin 578),
    scratch_capacity vals bounds bounded (299 : Fin 578),
    scratch_capacity vals bounds bounded (300 : Fin 578),
    scratch_capacity vals bounds bounded (301 : Fin 578),
    scratch_capacity vals bounds bounded (302 : Fin 578),
    scratch_capacity vals bounds bounded (303 : Fin 578),
    scratch_capacity vals bounds bounded (304 : Fin 578),
    scratch_capacity vals bounds bounded (305 : Fin 578),
    scratch_capacity vals bounds bounded (306 : Fin 578),
    scratch_capacity vals bounds bounded (307 : Fin 578),
    scratch_capacity vals bounds bounded (308 : Fin 578),
    scratch_capacity vals bounds bounded (309 : Fin 578),
    scratch_capacity vals bounds bounded (310 : Fin 578),
    scratch_capacity vals bounds bounded (311 : Fin 578),
    scratch_capacity vals bounds bounded (312 : Fin 578),
    scratch_capacity vals bounds bounded (313 : Fin 578),
    scratch_capacity vals bounds bounded (314 : Fin 578),
    scratch_capacity vals bounds bounded (315 : Fin 578),
    scratch_capacity vals bounds bounded (316 : Fin 578),
    scratch_capacity vals bounds bounded (317 : Fin 578),
    scratch_capacity vals bounds bounded (318 : Fin 578),
    scratch_capacity vals bounds bounded (319 : Fin 578)⟩

#axiomsClean scratch_slots_288

theorem scratch_slots_320 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vto_copy_31") ∧
    (512≤bounds "candidate_vmul") ∧
    (512≤bounds "candidate_vmul_1") ∧
    (512≤bounds "candidate_vmul_2") ∧
    (512≤bounds "candidate_vmul_3") ∧
    (512≤bounds "candidate_vmul_4") ∧
    (512≤bounds "candidate_vmul_5") ∧
    (512≤bounds "candidate_vmul_6") ∧
    (512≤bounds "candidate_vmul_7") ∧
    (512≤bounds "candidate_vmul_8") ∧
    (512≤bounds "candidate_vmul_9") ∧
    (512≤bounds "candidate_vmul_10") ∧
    (512≤bounds "candidate_vmul_11") ∧
    (512≤bounds "candidate_vmul_12") ∧
    (512≤bounds "candidate_vmul_13") ∧
    (512≤bounds "candidate_vmul_14") ∧
    (512≤bounds "candidate_vmul_15") ∧
    (512≤bounds "candidate_vmul_16") ∧
    (512≤bounds "candidate_vmul_17") ∧
    (512≤bounds "candidate_vmul_18") ∧
    (512≤bounds "candidate_vmul_19") ∧
    (512≤bounds "candidate_vmul_20") ∧
    (512≤bounds "candidate_vmul_21") ∧
    (512≤bounds "candidate_vmul_22") ∧
    (512≤bounds "candidate_vmul_23") ∧
    (512≤bounds "candidate_vmul_24") ∧
    (512≤bounds "candidate_vmul_25") ∧
    (512≤bounds "candidate_vmul_26") ∧
    (512≤bounds "candidate_vmul_27") ∧
    (512≤bounds "candidate_vmul_28") ∧
    (512≤bounds "candidate_vmul_29") ∧
    (512≤bounds "candidate_vmul_30") :=
  ⟨scratch_capacity vals bounds bounded (320 : Fin 578),
    scratch_capacity vals bounds bounded (321 : Fin 578),
    scratch_capacity vals bounds bounded (322 : Fin 578),
    scratch_capacity vals bounds bounded (323 : Fin 578),
    scratch_capacity vals bounds bounded (324 : Fin 578),
    scratch_capacity vals bounds bounded (325 : Fin 578),
    scratch_capacity vals bounds bounded (326 : Fin 578),
    scratch_capacity vals bounds bounded (327 : Fin 578),
    scratch_capacity vals bounds bounded (328 : Fin 578),
    scratch_capacity vals bounds bounded (329 : Fin 578),
    scratch_capacity vals bounds bounded (330 : Fin 578),
    scratch_capacity vals bounds bounded (331 : Fin 578),
    scratch_capacity vals bounds bounded (332 : Fin 578),
    scratch_capacity vals bounds bounded (333 : Fin 578),
    scratch_capacity vals bounds bounded (334 : Fin 578),
    scratch_capacity vals bounds bounded (335 : Fin 578),
    scratch_capacity vals bounds bounded (336 : Fin 578),
    scratch_capacity vals bounds bounded (337 : Fin 578),
    scratch_capacity vals bounds bounded (338 : Fin 578),
    scratch_capacity vals bounds bounded (339 : Fin 578),
    scratch_capacity vals bounds bounded (340 : Fin 578),
    scratch_capacity vals bounds bounded (341 : Fin 578),
    scratch_capacity vals bounds bounded (342 : Fin 578),
    scratch_capacity vals bounds bounded (343 : Fin 578),
    scratch_capacity vals bounds bounded (344 : Fin 578),
    scratch_capacity vals bounds bounded (345 : Fin 578),
    scratch_capacity vals bounds bounded (346 : Fin 578),
    scratch_capacity vals bounds bounded (347 : Fin 578),
    scratch_capacity vals bounds bounded (348 : Fin 578),
    scratch_capacity vals bounds bounded (349 : Fin 578),
    scratch_capacity vals bounds bounded (350 : Fin 578),
    scratch_capacity vals bounds bounded (351 : Fin 578)⟩

#axiomsClean scratch_slots_320

theorem scratch_slots_352 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vmul_31") ∧
    (512≤bounds "candidate_vlerp") ∧
    (512≤bounds "candidate_vlerp_1") ∧
    (512≤bounds "candidate_vlerp_2") ∧
    (512≤bounds "candidate_vlerp_3") ∧
    (512≤bounds "candidate_vlerp_4") ∧
    (512≤bounds "candidate_vlerp_5") ∧
    (512≤bounds "candidate_vlerp_6") ∧
    (512≤bounds "candidate_vlerp_7") ∧
    (512≤bounds "candidate_vlerp_8") ∧
    (512≤bounds "candidate_vlerp_9") ∧
    (512≤bounds "candidate_vlerp_10") ∧
    (512≤bounds "candidate_vlerp_11") ∧
    (512≤bounds "candidate_vlerp_12") ∧
    (512≤bounds "candidate_vlerp_13") ∧
    (512≤bounds "candidate_vlerp_14") ∧
    (512≤bounds "candidate_vlerp_15") ∧
    (512≤bounds "candidate_vlerp_16") ∧
    (512≤bounds "candidate_vlerp_17") ∧
    (512≤bounds "candidate_vlerp_18") ∧
    (512≤bounds "candidate_vlerp_19") ∧
    (512≤bounds "candidate_vlerp_20") ∧
    (512≤bounds "candidate_vlerp_21") ∧
    (512≤bounds "candidate_vlerp_22") ∧
    (512≤bounds "candidate_vlerp_23") ∧
    (512≤bounds "candidate_vlerp_24") ∧
    (512≤bounds "candidate_vlerp_25") ∧
    (512≤bounds "candidate_vlerp_26") ∧
    (512≤bounds "candidate_vlerp_27") ∧
    (512≤bounds "candidate_vlerp_28") ∧
    (512≤bounds "candidate_vlerp_29") ∧
    (512≤bounds "candidate_vlerp_30") :=
  ⟨scratch_capacity vals bounds bounded (352 : Fin 578),
    scratch_capacity vals bounds bounded (353 : Fin 578),
    scratch_capacity vals bounds bounded (354 : Fin 578),
    scratch_capacity vals bounds bounded (355 : Fin 578),
    scratch_capacity vals bounds bounded (356 : Fin 578),
    scratch_capacity vals bounds bounded (357 : Fin 578),
    scratch_capacity vals bounds bounded (358 : Fin 578),
    scratch_capacity vals bounds bounded (359 : Fin 578),
    scratch_capacity vals bounds bounded (360 : Fin 578),
    scratch_capacity vals bounds bounded (361 : Fin 578),
    scratch_capacity vals bounds bounded (362 : Fin 578),
    scratch_capacity vals bounds bounded (363 : Fin 578),
    scratch_capacity vals bounds bounded (364 : Fin 578),
    scratch_capacity vals bounds bounded (365 : Fin 578),
    scratch_capacity vals bounds bounded (366 : Fin 578),
    scratch_capacity vals bounds bounded (367 : Fin 578),
    scratch_capacity vals bounds bounded (368 : Fin 578),
    scratch_capacity vals bounds bounded (369 : Fin 578),
    scratch_capacity vals bounds bounded (370 : Fin 578),
    scratch_capacity vals bounds bounded (371 : Fin 578),
    scratch_capacity vals bounds bounded (372 : Fin 578),
    scratch_capacity vals bounds bounded (373 : Fin 578),
    scratch_capacity vals bounds bounded (374 : Fin 578),
    scratch_capacity vals bounds bounded (375 : Fin 578),
    scratch_capacity vals bounds bounded (376 : Fin 578),
    scratch_capacity vals bounds bounded (377 : Fin 578),
    scratch_capacity vals bounds bounded (378 : Fin 578),
    scratch_capacity vals bounds bounded (379 : Fin 578),
    scratch_capacity vals bounds bounded (380 : Fin 578),
    scratch_capacity vals bounds bounded (381 : Fin 578),
    scratch_capacity vals bounds bounded (382 : Fin 578),
    scratch_capacity vals bounds bounded (383 : Fin 578)⟩

#axiomsClean scratch_slots_352

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
