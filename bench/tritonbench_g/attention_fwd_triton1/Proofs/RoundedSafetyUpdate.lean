import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetyLoads
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 30000

theorem later_safe (M : Algebra Ext) (c : Shape) (bounds : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList M bounds (Program.later c) s := by
  apply pure_list
  intro st member t
  simp only [Program.later,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with rfl|rfl
  all_goals simp only [Program.put,Program.comp,Program.cast,Program.ref,Program.dot,Program.add,Program.carryDot,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,and_self]

theorem update_safe (M : Algebra Ext) (c : Shape) (ifcond : Bool) (bounds : RegionName→Nat) (s : State Ext) :
    Safety.stepSafe M bounds (Program.update c ifcond) s := by
  have carrySafe : Safety.traceSafeList M bounds [Program.put "b_h" (Program.carryDot c)] s := by
    apply pure_list
    intro st member t
    simp only [List.mem_singleton] at member
    subst st
    simp only [Program.put,Program.comp,Program.ref,Program.dot,Program.carryDot,
      Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,and_self]
  have inner : Safety.stepSafe M bounds
      (.ifThenElse (.eq .nat .nil (.ref .nat [] "i") (.constNat 0))
        [Program.put "b_h" (Program.carryDot c)] (Program.later c)) s := by
    rw [Safety.stepSafe_unfold]
    simp only [Safety.safeOp_unfold,true_and]
    cases h : evalOp M none (.eq .nat .nil (.ref .nat [] "i") (.constNat 0)) s with
    | none => simp only [h]
    | some b => simp only [h];split <;> first | exact carrySafe | exact later_safe M c bounds s
  cases ifcond <;> rw [Program.update,Safety.stepSafe_unfold] <;> simp only [
    Safety.safeOp_unfold,evalOp_unfold,Bool.false_eq_true,if_false,if_true,true_and]
  · exact later_safe M c bounds s
  · exact Safety.traceSafeList_cons_intro inner (fun t _=>Safety.traceSafeList_nil _ _ _)

theorem update_safe_map (r : Rounding) (p : Plans) (c : Shape) (flag : Bool) : StepSafeMap r p (Program.update c flag) :=
  fun b s _=>update_safe (model r p) c flag b (S r p s)
#axiomsClean update_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
