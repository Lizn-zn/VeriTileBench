import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetySave
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem loads_safe_map (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) : ListSafeMap r p (Program.loads c scale) := by
  unfold Program.loads
  apply cons_safe_map
  · apply load_map
  · apply load_safe_map
  apply cons_safe_map
  · apply put_map;apply cast_map;apply mul_map;apply ref_map;apply const_map
  · apply put_pure_safe_map
    intro b s; simp only [Program.cast,Program.ref,Safety.safeOp_unfold,and_self]
  apply cons_safe_map
  · apply load_map
  · apply load_safe_map
  apply cons_safe_map
  · apply load_map
  · apply load_safe_map
  apply cons_safe_map
  · apply put_map;apply dot_map <;> apply ref_map
  · apply put_pure_safe_map
    intro b s; simp only [Program.dot,Program.ref,Safety.safeOp_unfold,and_self]
  apply cons_safe_map
  · apply put_map;apply dot_map;apply cast_map;apply ref_map;apply ref_map
  · apply put_pure_safe_map
    intro b s; simp only [Program.dot,Program.cast,Program.ref,Safety.safeOp_unfold,and_self]
  intro b s h;exact Safety.traceSafeList_nil _ _ _

#axiomsClean loads_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
