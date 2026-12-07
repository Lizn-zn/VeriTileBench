import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.ConfigChannelBounds

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

theorem scratch_slots_512 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vdiv_31") ∧
    (512≤bounds "candidate_vadd") ∧
    (512≤bounds "candidate_vadd_1") ∧
    (512≤bounds "candidate_vadd_2") ∧
    (512≤bounds "candidate_vadd_3") ∧
    (512≤bounds "candidate_vadd_4") ∧
    (512≤bounds "candidate_vadd_5") ∧
    (512≤bounds "candidate_vadd_6") ∧
    (512≤bounds "candidate_vadd_7") ∧
    (512≤bounds "candidate_vadd_8") ∧
    (512≤bounds "candidate_vadd_9") ∧
    (512≤bounds "candidate_vadd_10") ∧
    (512≤bounds "candidate_vadd_11") ∧
    (512≤bounds "candidate_vadd_12") ∧
    (512≤bounds "candidate_vadd_13") ∧
    (512≤bounds "candidate_vadd_14") ∧
    (512≤bounds "candidate_vadd_15") ∧
    (512≤bounds "candidate_vadd_16") ∧
    (512≤bounds "candidate_vadd_17") ∧
    (512≤bounds "candidate_vadd_18") ∧
    (512≤bounds "candidate_vadd_19") ∧
    (512≤bounds "candidate_vadd_20") ∧
    (512≤bounds "candidate_vadd_21") ∧
    (512≤bounds "candidate_vadd_22") ∧
    (512≤bounds "candidate_vadd_23") ∧
    (512≤bounds "candidate_vadd_24") ∧
    (512≤bounds "candidate_vadd_25") ∧
    (512≤bounds "candidate_vadd_26") ∧
    (512≤bounds "candidate_vadd_27") ∧
    (512≤bounds "candidate_vadd_28") ∧
    (512≤bounds "candidate_vadd_29") ∧
    (512≤bounds "candidate_vadd_30") :=
  ⟨scratch_capacity vals bounds bounded (512 : Fin 578),
    scratch_capacity vals bounds bounded (513 : Fin 578),
    scratch_capacity vals bounds bounded (514 : Fin 578),
    scratch_capacity vals bounds bounded (515 : Fin 578),
    scratch_capacity vals bounds bounded (516 : Fin 578),
    scratch_capacity vals bounds bounded (517 : Fin 578),
    scratch_capacity vals bounds bounded (518 : Fin 578),
    scratch_capacity vals bounds bounded (519 : Fin 578),
    scratch_capacity vals bounds bounded (520 : Fin 578),
    scratch_capacity vals bounds bounded (521 : Fin 578),
    scratch_capacity vals bounds bounded (522 : Fin 578),
    scratch_capacity vals bounds bounded (523 : Fin 578),
    scratch_capacity vals bounds bounded (524 : Fin 578),
    scratch_capacity vals bounds bounded (525 : Fin 578),
    scratch_capacity vals bounds bounded (526 : Fin 578),
    scratch_capacity vals bounds bounded (527 : Fin 578),
    scratch_capacity vals bounds bounded (528 : Fin 578),
    scratch_capacity vals bounds bounded (529 : Fin 578),
    scratch_capacity vals bounds bounded (530 : Fin 578),
    scratch_capacity vals bounds bounded (531 : Fin 578),
    scratch_capacity vals bounds bounded (532 : Fin 578),
    scratch_capacity vals bounds bounded (533 : Fin 578),
    scratch_capacity vals bounds bounded (534 : Fin 578),
    scratch_capacity vals bounds bounded (535 : Fin 578),
    scratch_capacity vals bounds bounded (536 : Fin 578),
    scratch_capacity vals bounds bounded (537 : Fin 578),
    scratch_capacity vals bounds bounded (538 : Fin 578),
    scratch_capacity vals bounds bounded (539 : Fin 578),
    scratch_capacity vals bounds bounded (540 : Fin 578),
    scratch_capacity vals bounds bounded (541 : Fin 578),
    scratch_capacity vals bounds bounded (542 : Fin 578),
    scratch_capacity vals bounds bounded (543 : Fin 578)⟩

#axiomsClean scratch_slots_512

theorem scratch_slots_544 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vadd_31") ∧
    (512≤bounds "candidate_vaddcdiv") ∧
    (512≤bounds "candidate_vaddcdiv_1") ∧
    (512≤bounds "candidate_vaddcdiv_2") ∧
    (512≤bounds "candidate_vaddcdiv_3") ∧
    (512≤bounds "candidate_vaddcdiv_4") ∧
    (512≤bounds "candidate_vaddcdiv_5") ∧
    (512≤bounds "candidate_vaddcdiv_6") ∧
    (512≤bounds "candidate_vaddcdiv_7") ∧
    (512≤bounds "candidate_vaddcdiv_8") ∧
    (512≤bounds "candidate_vaddcdiv_9") ∧
    (512≤bounds "candidate_vaddcdiv_10") ∧
    (512≤bounds "candidate_vaddcdiv_11") ∧
    (512≤bounds "candidate_vaddcdiv_12") ∧
    (512≤bounds "candidate_vaddcdiv_13") ∧
    (512≤bounds "candidate_vaddcdiv_14") ∧
    (512≤bounds "candidate_vaddcdiv_15") ∧
    (512≤bounds "candidate_vaddcdiv_16") ∧
    (512≤bounds "candidate_vaddcdiv_17") ∧
    (512≤bounds "candidate_vaddcdiv_18") ∧
    (512≤bounds "candidate_vaddcdiv_19") ∧
    (512≤bounds "candidate_vaddcdiv_20") ∧
    (512≤bounds "candidate_vaddcdiv_21") ∧
    (512≤bounds "candidate_vaddcdiv_22") ∧
    (512≤bounds "candidate_vaddcdiv_23") ∧
    (512≤bounds "candidate_vaddcdiv_24") ∧
    (512≤bounds "candidate_vaddcdiv_25") ∧
    (512≤bounds "candidate_vaddcdiv_26") ∧
    (512≤bounds "candidate_vaddcdiv_27") ∧
    (512≤bounds "candidate_vaddcdiv_28") ∧
    (512≤bounds "candidate_vaddcdiv_29") ∧
    (512≤bounds "candidate_vaddcdiv_30") :=
  ⟨scratch_capacity vals bounds bounded (544 : Fin 578),
    scratch_capacity vals bounds bounded (545 : Fin 578),
    scratch_capacity vals bounds bounded (546 : Fin 578),
    scratch_capacity vals bounds bounded (547 : Fin 578),
    scratch_capacity vals bounds bounded (548 : Fin 578),
    scratch_capacity vals bounds bounded (549 : Fin 578),
    scratch_capacity vals bounds bounded (550 : Fin 578),
    scratch_capacity vals bounds bounded (551 : Fin 578),
    scratch_capacity vals bounds bounded (552 : Fin 578),
    scratch_capacity vals bounds bounded (553 : Fin 578),
    scratch_capacity vals bounds bounded (554 : Fin 578),
    scratch_capacity vals bounds bounded (555 : Fin 578),
    scratch_capacity vals bounds bounded (556 : Fin 578),
    scratch_capacity vals bounds bounded (557 : Fin 578),
    scratch_capacity vals bounds bounded (558 : Fin 578),
    scratch_capacity vals bounds bounded (559 : Fin 578),
    scratch_capacity vals bounds bounded (560 : Fin 578),
    scratch_capacity vals bounds bounded (561 : Fin 578),
    scratch_capacity vals bounds bounded (562 : Fin 578),
    scratch_capacity vals bounds bounded (563 : Fin 578),
    scratch_capacity vals bounds bounded (564 : Fin 578),
    scratch_capacity vals bounds bounded (565 : Fin 578),
    scratch_capacity vals bounds bounded (566 : Fin 578),
    scratch_capacity vals bounds bounded (567 : Fin 578),
    scratch_capacity vals bounds bounded (568 : Fin 578),
    scratch_capacity vals bounds bounded (569 : Fin 578),
    scratch_capacity vals bounds bounded (570 : Fin 578),
    scratch_capacity vals bounds bounded (571 : Fin 578),
    scratch_capacity vals bounds bounded (572 : Fin 578),
    scratch_capacity vals bounds bounded (573 : Fin 578),
    scratch_capacity vals bounds bounded (574 : Fin 578),
    scratch_capacity vals bounds bounded (575 : Fin 578)⟩

#axiomsClean scratch_slots_544

theorem scratch_slots_576 {α : Type} (vals : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds vals) :
    (512≤bounds "candidate_vaddcdiv_31") ∧
    (16384≤bounds "candidate_vstack") :=
  ⟨scratch_capacity vals bounds bounded (576 : Fin 578),
    scratch_capacity vals bounds bounded (577 : Fin 578)⟩

#axiomsClean scratch_slots_576

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
