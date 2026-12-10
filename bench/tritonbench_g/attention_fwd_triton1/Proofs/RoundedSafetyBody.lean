import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetyUpdate
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem body_safe_map (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool) : ListSafeMap r p (Program.body c scale storeFlag ifcond) := by
  unfold Program.body
  apply append_safe_map
  · apply append_map
    · apply append_map
      · apply pointers_map
      · apply cons_map
        · apply save_map
        · intro s;simp [run]
    · apply loads_map
  · apply append_safe_map
    · apply append_map
      · apply pointers_map
      · apply cons_map
        · apply save_map
        · intro s; simp [run]
    · apply append_safe_map
      · apply pointers_map
      · apply pointers_safe_map
      · apply cons_safe_map
        · apply save_map
        · apply save_safe_map
        · intro b s h;exact Safety.traceSafeList_nil _ _ _
    · apply loads_safe_map
  · apply cons_safe_map
    · apply update_map
    · apply update_safe_map
    · apply cons_safe_map
      · apply store_map
      · apply store_safe_map
      · intro b s h;exact Safety.traceSafeList_nil _ _ _
#axiomsClean body_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
