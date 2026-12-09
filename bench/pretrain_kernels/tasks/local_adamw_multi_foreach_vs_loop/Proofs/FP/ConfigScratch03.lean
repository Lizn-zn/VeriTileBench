import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ConfigChannelBounds

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

theorem scratch_slots_384 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vlerp_31") ∧
    (512≤bounds "candidate_vmul_32") ∧
    (512≤bounds "candidate_vmul_33") ∧
    (512≤bounds "candidate_vmul_34") ∧
    (512≤bounds "candidate_vmul_35") ∧
    (512≤bounds "candidate_vmul_36") ∧
    (512≤bounds "candidate_vmul_37") ∧
    (512≤bounds "candidate_vmul_38") ∧
    (512≤bounds "candidate_vmul_39") ∧
    (512≤bounds "candidate_vmul_40") ∧
    (512≤bounds "candidate_vmul_41") ∧
    (512≤bounds "candidate_vmul_42") ∧
    (512≤bounds "candidate_vmul_43") ∧
    (512≤bounds "candidate_vmul_44") ∧
    (512≤bounds "candidate_vmul_45") ∧
    (512≤bounds "candidate_vmul_46") ∧
    (512≤bounds "candidate_vmul_47") ∧
    (512≤bounds "candidate_vmul_48") ∧
    (512≤bounds "candidate_vmul_49") ∧
    (512≤bounds "candidate_vmul_50") ∧
    (512≤bounds "candidate_vmul_51") ∧
    (512≤bounds "candidate_vmul_52") ∧
    (512≤bounds "candidate_vmul_53") ∧
    (512≤bounds "candidate_vmul_54") ∧
    (512≤bounds "candidate_vmul_55") ∧
    (512≤bounds "candidate_vmul_56") ∧
    (512≤bounds "candidate_vmul_57") ∧
    (512≤bounds "candidate_vmul_58") ∧
    (512≤bounds "candidate_vmul_59") ∧
    (512≤bounds "candidate_vmul_60") ∧
    (512≤bounds "candidate_vmul_61") ∧
    (512≤bounds "candidate_vmul_62") :=
  ⟨scratch_capacity vals bounds bounded (384 : Fin 578),
    scratch_capacity vals bounds bounded (385 : Fin 578),
    scratch_capacity vals bounds bounded (386 : Fin 578),
    scratch_capacity vals bounds bounded (387 : Fin 578),
    scratch_capacity vals bounds bounded (388 : Fin 578),
    scratch_capacity vals bounds bounded (389 : Fin 578),
    scratch_capacity vals bounds bounded (390 : Fin 578),
    scratch_capacity vals bounds bounded (391 : Fin 578),
    scratch_capacity vals bounds bounded (392 : Fin 578),
    scratch_capacity vals bounds bounded (393 : Fin 578),
    scratch_capacity vals bounds bounded (394 : Fin 578),
    scratch_capacity vals bounds bounded (395 : Fin 578),
    scratch_capacity vals bounds bounded (396 : Fin 578),
    scratch_capacity vals bounds bounded (397 : Fin 578),
    scratch_capacity vals bounds bounded (398 : Fin 578),
    scratch_capacity vals bounds bounded (399 : Fin 578),
    scratch_capacity vals bounds bounded (400 : Fin 578),
    scratch_capacity vals bounds bounded (401 : Fin 578),
    scratch_capacity vals bounds bounded (402 : Fin 578),
    scratch_capacity vals bounds bounded (403 : Fin 578),
    scratch_capacity vals bounds bounded (404 : Fin 578),
    scratch_capacity vals bounds bounded (405 : Fin 578),
    scratch_capacity vals bounds bounded (406 : Fin 578),
    scratch_capacity vals bounds bounded (407 : Fin 578),
    scratch_capacity vals bounds bounded (408 : Fin 578),
    scratch_capacity vals bounds bounded (409 : Fin 578),
    scratch_capacity vals bounds bounded (410 : Fin 578),
    scratch_capacity vals bounds bounded (411 : Fin 578),
    scratch_capacity vals bounds bounded (412 : Fin 578),
    scratch_capacity vals bounds bounded (413 : Fin 578),
    scratch_capacity vals bounds bounded (414 : Fin 578),
    scratch_capacity vals bounds bounded (415 : Fin 578)⟩

#axiomsClean scratch_slots_384

theorem scratch_slots_416 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vmul_63") ∧
    (512≤bounds "candidate_vaddcmul") ∧
    (512≤bounds "candidate_vaddcmul_1") ∧
    (512≤bounds "candidate_vaddcmul_2") ∧
    (512≤bounds "candidate_vaddcmul_3") ∧
    (512≤bounds "candidate_vaddcmul_4") ∧
    (512≤bounds "candidate_vaddcmul_5") ∧
    (512≤bounds "candidate_vaddcmul_6") ∧
    (512≤bounds "candidate_vaddcmul_7") ∧
    (512≤bounds "candidate_vaddcmul_8") ∧
    (512≤bounds "candidate_vaddcmul_9") ∧
    (512≤bounds "candidate_vaddcmul_10") ∧
    (512≤bounds "candidate_vaddcmul_11") ∧
    (512≤bounds "candidate_vaddcmul_12") ∧
    (512≤bounds "candidate_vaddcmul_13") ∧
    (512≤bounds "candidate_vaddcmul_14") ∧
    (512≤bounds "candidate_vaddcmul_15") ∧
    (512≤bounds "candidate_vaddcmul_16") ∧
    (512≤bounds "candidate_vaddcmul_17") ∧
    (512≤bounds "candidate_vaddcmul_18") ∧
    (512≤bounds "candidate_vaddcmul_19") ∧
    (512≤bounds "candidate_vaddcmul_20") ∧
    (512≤bounds "candidate_vaddcmul_21") ∧
    (512≤bounds "candidate_vaddcmul_22") ∧
    (512≤bounds "candidate_vaddcmul_23") ∧
    (512≤bounds "candidate_vaddcmul_24") ∧
    (512≤bounds "candidate_vaddcmul_25") ∧
    (512≤bounds "candidate_vaddcmul_26") ∧
    (512≤bounds "candidate_vaddcmul_27") ∧
    (512≤bounds "candidate_vaddcmul_28") ∧
    (512≤bounds "candidate_vaddcmul_29") ∧
    (512≤bounds "candidate_vaddcmul_30") :=
  ⟨scratch_capacity vals bounds bounded (416 : Fin 578),
    scratch_capacity vals bounds bounded (417 : Fin 578),
    scratch_capacity vals bounds bounded (418 : Fin 578),
    scratch_capacity vals bounds bounded (419 : Fin 578),
    scratch_capacity vals bounds bounded (420 : Fin 578),
    scratch_capacity vals bounds bounded (421 : Fin 578),
    scratch_capacity vals bounds bounded (422 : Fin 578),
    scratch_capacity vals bounds bounded (423 : Fin 578),
    scratch_capacity vals bounds bounded (424 : Fin 578),
    scratch_capacity vals bounds bounded (425 : Fin 578),
    scratch_capacity vals bounds bounded (426 : Fin 578),
    scratch_capacity vals bounds bounded (427 : Fin 578),
    scratch_capacity vals bounds bounded (428 : Fin 578),
    scratch_capacity vals bounds bounded (429 : Fin 578),
    scratch_capacity vals bounds bounded (430 : Fin 578),
    scratch_capacity vals bounds bounded (431 : Fin 578),
    scratch_capacity vals bounds bounded (432 : Fin 578),
    scratch_capacity vals bounds bounded (433 : Fin 578),
    scratch_capacity vals bounds bounded (434 : Fin 578),
    scratch_capacity vals bounds bounded (435 : Fin 578),
    scratch_capacity vals bounds bounded (436 : Fin 578),
    scratch_capacity vals bounds bounded (437 : Fin 578),
    scratch_capacity vals bounds bounded (438 : Fin 578),
    scratch_capacity vals bounds bounded (439 : Fin 578),
    scratch_capacity vals bounds bounded (440 : Fin 578),
    scratch_capacity vals bounds bounded (441 : Fin 578),
    scratch_capacity vals bounds bounded (442 : Fin 578),
    scratch_capacity vals bounds bounded (443 : Fin 578),
    scratch_capacity vals bounds bounded (444 : Fin 578),
    scratch_capacity vals bounds bounded (445 : Fin 578),
    scratch_capacity vals bounds bounded (446 : Fin 578),
    scratch_capacity vals bounds bounded (447 : Fin 578)⟩

#axiomsClean scratch_slots_416

theorem scratch_slots_448 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vaddcmul_31") ∧
    (512≤bounds "candidate_vsqrt") ∧
    (512≤bounds "candidate_vsqrt_1") ∧
    (512≤bounds "candidate_vsqrt_2") ∧
    (512≤bounds "candidate_vsqrt_3") ∧
    (512≤bounds "candidate_vsqrt_4") ∧
    (512≤bounds "candidate_vsqrt_5") ∧
    (512≤bounds "candidate_vsqrt_6") ∧
    (512≤bounds "candidate_vsqrt_7") ∧
    (512≤bounds "candidate_vsqrt_8") ∧
    (512≤bounds "candidate_vsqrt_9") ∧
    (512≤bounds "candidate_vsqrt_10") ∧
    (512≤bounds "candidate_vsqrt_11") ∧
    (512≤bounds "candidate_vsqrt_12") ∧
    (512≤bounds "candidate_vsqrt_13") ∧
    (512≤bounds "candidate_vsqrt_14") ∧
    (512≤bounds "candidate_vsqrt_15") ∧
    (512≤bounds "candidate_vsqrt_16") ∧
    (512≤bounds "candidate_vsqrt_17") ∧
    (512≤bounds "candidate_vsqrt_18") ∧
    (512≤bounds "candidate_vsqrt_19") ∧
    (512≤bounds "candidate_vsqrt_20") ∧
    (512≤bounds "candidate_vsqrt_21") ∧
    (512≤bounds "candidate_vsqrt_22") ∧
    (512≤bounds "candidate_vsqrt_23") ∧
    (512≤bounds "candidate_vsqrt_24") ∧
    (512≤bounds "candidate_vsqrt_25") ∧
    (512≤bounds "candidate_vsqrt_26") ∧
    (512≤bounds "candidate_vsqrt_27") ∧
    (512≤bounds "candidate_vsqrt_28") ∧
    (512≤bounds "candidate_vsqrt_29") ∧
    (512≤bounds "candidate_vsqrt_30") :=
  ⟨scratch_capacity vals bounds bounded (448 : Fin 578),
    scratch_capacity vals bounds bounded (449 : Fin 578),
    scratch_capacity vals bounds bounded (450 : Fin 578),
    scratch_capacity vals bounds bounded (451 : Fin 578),
    scratch_capacity vals bounds bounded (452 : Fin 578),
    scratch_capacity vals bounds bounded (453 : Fin 578),
    scratch_capacity vals bounds bounded (454 : Fin 578),
    scratch_capacity vals bounds bounded (455 : Fin 578),
    scratch_capacity vals bounds bounded (456 : Fin 578),
    scratch_capacity vals bounds bounded (457 : Fin 578),
    scratch_capacity vals bounds bounded (458 : Fin 578),
    scratch_capacity vals bounds bounded (459 : Fin 578),
    scratch_capacity vals bounds bounded (460 : Fin 578),
    scratch_capacity vals bounds bounded (461 : Fin 578),
    scratch_capacity vals bounds bounded (462 : Fin 578),
    scratch_capacity vals bounds bounded (463 : Fin 578),
    scratch_capacity vals bounds bounded (464 : Fin 578),
    scratch_capacity vals bounds bounded (465 : Fin 578),
    scratch_capacity vals bounds bounded (466 : Fin 578),
    scratch_capacity vals bounds bounded (467 : Fin 578),
    scratch_capacity vals bounds bounded (468 : Fin 578),
    scratch_capacity vals bounds bounded (469 : Fin 578),
    scratch_capacity vals bounds bounded (470 : Fin 578),
    scratch_capacity vals bounds bounded (471 : Fin 578),
    scratch_capacity vals bounds bounded (472 : Fin 578),
    scratch_capacity vals bounds bounded (473 : Fin 578),
    scratch_capacity vals bounds bounded (474 : Fin 578),
    scratch_capacity vals bounds bounded (475 : Fin 578),
    scratch_capacity vals bounds bounded (476 : Fin 578),
    scratch_capacity vals bounds bounded (477 : Fin 578),
    scratch_capacity vals bounds bounded (478 : Fin 578),
    scratch_capacity vals bounds bounded (479 : Fin 578)⟩

#axiomsClean scratch_slots_448

theorem scratch_slots_480 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vsqrt_31") ∧
    (512≤bounds "candidate_vdiv") ∧
    (512≤bounds "candidate_vdiv_1") ∧
    (512≤bounds "candidate_vdiv_2") ∧
    (512≤bounds "candidate_vdiv_3") ∧
    (512≤bounds "candidate_vdiv_4") ∧
    (512≤bounds "candidate_vdiv_5") ∧
    (512≤bounds "candidate_vdiv_6") ∧
    (512≤bounds "candidate_vdiv_7") ∧
    (512≤bounds "candidate_vdiv_8") ∧
    (512≤bounds "candidate_vdiv_9") ∧
    (512≤bounds "candidate_vdiv_10") ∧
    (512≤bounds "candidate_vdiv_11") ∧
    (512≤bounds "candidate_vdiv_12") ∧
    (512≤bounds "candidate_vdiv_13") ∧
    (512≤bounds "candidate_vdiv_14") ∧
    (512≤bounds "candidate_vdiv_15") ∧
    (512≤bounds "candidate_vdiv_16") ∧
    (512≤bounds "candidate_vdiv_17") ∧
    (512≤bounds "candidate_vdiv_18") ∧
    (512≤bounds "candidate_vdiv_19") ∧
    (512≤bounds "candidate_vdiv_20") ∧
    (512≤bounds "candidate_vdiv_21") ∧
    (512≤bounds "candidate_vdiv_22") ∧
    (512≤bounds "candidate_vdiv_23") ∧
    (512≤bounds "candidate_vdiv_24") ∧
    (512≤bounds "candidate_vdiv_25") ∧
    (512≤bounds "candidate_vdiv_26") ∧
    (512≤bounds "candidate_vdiv_27") ∧
    (512≤bounds "candidate_vdiv_28") ∧
    (512≤bounds "candidate_vdiv_29") ∧
    (512≤bounds "candidate_vdiv_30") :=
  ⟨scratch_capacity vals bounds bounded (480 : Fin 578),
    scratch_capacity vals bounds bounded (481 : Fin 578),
    scratch_capacity vals bounds bounded (482 : Fin 578),
    scratch_capacity vals bounds bounded (483 : Fin 578),
    scratch_capacity vals bounds bounded (484 : Fin 578),
    scratch_capacity vals bounds bounded (485 : Fin 578),
    scratch_capacity vals bounds bounded (486 : Fin 578),
    scratch_capacity vals bounds bounded (487 : Fin 578),
    scratch_capacity vals bounds bounded (488 : Fin 578),
    scratch_capacity vals bounds bounded (489 : Fin 578),
    scratch_capacity vals bounds bounded (490 : Fin 578),
    scratch_capacity vals bounds bounded (491 : Fin 578),
    scratch_capacity vals bounds bounded (492 : Fin 578),
    scratch_capacity vals bounds bounded (493 : Fin 578),
    scratch_capacity vals bounds bounded (494 : Fin 578),
    scratch_capacity vals bounds bounded (495 : Fin 578),
    scratch_capacity vals bounds bounded (496 : Fin 578),
    scratch_capacity vals bounds bounded (497 : Fin 578),
    scratch_capacity vals bounds bounded (498 : Fin 578),
    scratch_capacity vals bounds bounded (499 : Fin 578),
    scratch_capacity vals bounds bounded (500 : Fin 578),
    scratch_capacity vals bounds bounded (501 : Fin 578),
    scratch_capacity vals bounds bounded (502 : Fin 578),
    scratch_capacity vals bounds bounded (503 : Fin 578),
    scratch_capacity vals bounds bounded (504 : Fin 578),
    scratch_capacity vals bounds bounded (505 : Fin 578),
    scratch_capacity vals bounds bounded (506 : Fin 578),
    scratch_capacity vals bounds bounded (507 : Fin 578),
    scratch_capacity vals bounds bounded (508 : Fin 578),
    scratch_capacity vals bounds bounded (509 : Fin 578),
    scratch_capacity vals bounds bounded (510 : Fin 578),
    scratch_capacity vals bounds bounded (511 : Fin 578)⟩

#axiomsClean scratch_slots_480

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
