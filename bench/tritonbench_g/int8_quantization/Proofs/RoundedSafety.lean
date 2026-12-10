import bench.tritonbench_g.int8_quantization.Proofs.RoundedSafetyParts
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002 Safety
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem source_safe (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (s : State Ext) (bounds : RegionName→Nat)
    (input : ∀ i, Model.active p s i → Model.offset p s i < bounds xRegion)
    (output : ∀ i, Model.active p s i → Model.offset p s i < bounds outRegion)
    (scale : Model.group p s < bounds scaleRegion) :
    TraceSafe (model r plans) bounds (_per_block_int8_repairedKernel p) s := by
  have whole : (_per_block_int8_repairedKernel p).surfaceBody=Revision002.segment p 0 21++Revision002.segment p 21 2:=rfl
  have first : Revision002.segment p 0 21=Revision002.segment p 0 8++Revision002.segment p 8 13:=rfl
  unfold TraceSafe
  rw [whole,traceSafeList_append]
  refine ⟨?_,?_⟩
  · rw [first,traceSafeList_append]
    exact ⟨actual_prefix_safe (model r plans) (ops r plans) p s bounds input,
      fun t _=>actual_middle_safe (model r plans) (ops r plans) p t bounds⟩
  · intro t ht
    rw [initial_original r plans ok p positive] at ht
    cases ht
    exact actual_stores_safe (model r plans) (ops r plans) p positive s bounds output scale

theorem candidate_safe (r : Rounding) (plans : Plans) (ok : AdmitsTable r) (p : Parameters)
    (positive : 0 < p.width) (s : State Ext) (bounds : RegionName→Nat)
    (input : ∀ i, Model.active p s i → Model.offset p s i < bounds xRegion)
    (output : ∀ i, Model.active p s i → Model.offset p s i < bounds outRegion)
    (scale : Model.group p s < bounds scaleRegion) :
    TraceSafe (model r plans) bounds (_per_block_int8_repaired_candidateKernel p) s := by
  have whole : (_per_block_int8_repaired_candidateKernel p).surfaceBody=BiasFold.segment p 0 21++Revision002.segment p 21 2:=rfl
  have first : BiasFold.segment p 0 21=Revision002.segment p 0 8++BiasFold.segment p 8 13:=rfl
  unfold TraceSafe
  rw [whole,traceSafeList_append]
  refine ⟨?_,?_⟩
  · rw [first,traceSafeList_append]
    exact ⟨actual_prefix_safe (model r plans) (ops r plans) p s bounds input,
      fun t _=>actual_candidate_middle_safe (model r plans) (ops r plans) p t bounds⟩
  · intro t ht
    rw [initial_candidate r plans ok p positive] at ht
    cases ht
    exact actual_stores_safe (model r plans) (ops r plans) p positive s bounds output scale

#axiomsClean source_safe
#axiomsClean candidate_safe
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
