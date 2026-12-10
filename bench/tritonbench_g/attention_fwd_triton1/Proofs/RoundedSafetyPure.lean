import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetyMemory
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem pure_list (M : Algebra Ext) (code : List ComputeStmt) (bounds : RegionName → Nat)
    (safe : ∀ st∈code, ∀ s : State Ext, Safety.stepSafe M bounds st s)
    (s : State Ext) : Safety.traceSafeList M bounds code s := by
  induction code generalizing s with
  | nil => exact Safety.traceSafeList_nil _ _ _
  | cons st rest ih =>
    apply Safety.traceSafeList_cons_intro (safe st (by simp) s)
    intro t _
    exact ih (fun st h => safe st (by simp [h])) t

theorem pure_pointer (M : Algebra Ext) (name region : String) (parent block strides : List Nat)
    (base : Op .nat []) (offsets : List (Op .nat [])) (bounds : RegionName → Nat)
    (s : State Ext) (baseSafe : Safety.safeOp M none bounds s base)
    (offsetSafe : ∀ off∈offsets, Safety.safeOp M none bounds s off) :
    Safety.stepSafe M bounds (Program.pointer name region parent block strides base offsets) s := by
  simp only [Program.pointer,Safety.stepSafe_unfold,Safety.safeExpr_unfold]
  rw [Safety.safeOp_unfold]
  exact ⟨baseSafe,offsetSafe⟩

theorem pointers_safe_map (r : Rounding) (p : Plans) (c : Shape) : ListSafeMap r p (Program.pointers c) := by
  intro b s h
  apply pure_list
  intro st member t
  simp only [Program.pointers,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with rfl|rfl|rfl|rfl|rfl
  all_goals apply pure_pointer
  all_goals first
    | (intro off member
       simp only [List.mem_cons,List.not_mem_nil,or_false] at member
       rcases member with rfl|rfl
       all_goals simp only [Program.times,Program.headTimes,Safety.safeOp_unfold,and_self])
    | simp only [Program.times,Program.headTimes,Safety.safeOp_unfold,and_self]

theorem put_pure_safe_map (r : Rounding) (p : Plans) {sh : TileShape} (name : String) (e : Op .real sh)
    (pure : ∀ b s,Safety.safeOp (model r p) (some .fp32) b s e) : StepSafeMap r p (Program.put name e) := by
  intro b s _
  simpa [Program.put,Program.comp,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold] using pure b (S r p s)

#axiomsClean pointers_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
