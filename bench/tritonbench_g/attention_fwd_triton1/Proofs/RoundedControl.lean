import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedExpressions
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem pointers_map (r : Rounding) (p : Plans) (c : Shape) : ListMap r p (Program.pointers c) := by
  intro s
  cases hh : s.regs .int [] "i_bh" <;> cases hi : s.regs .nat [] "i" <;>
    simp [Program.pointers,Program.pointer,Program.times,Program.headTimes,run,step,evalExpr,evalOp_unfold,evalOffsets,
      numeric,bop,State.setReg_ne_name,hh,hi,mapValue,Option.bind]
  all_goals try rfl

theorem save_map (r : Rounding) (p : Plans) (c : Shape) (flag : Bool) : StepMap r p (Program.save c flag) := by
  intro s
  cases flag <;> simp [Program.save,step,evalOp_unfold,run,Option.bind,←store_map r p c.D c.D "p_h" "b_h" [] s]
  cases step algebra (Program.store c.D c.D "p_h" "b_h" []) s <;> rfl

theorem loads_map (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) : ListMap r p (Program.loads c scale) := by
  unfold Program.loads
  apply cons_map
  · apply load_map
  apply cons_map
  · apply put_map
    apply cast_map
    apply mul_map
    · apply ref_map
    · apply const_map
  apply cons_map
  · apply load_map
  apply cons_map
  · apply load_map
  apply cons_map
  · apply put_map
    apply dot_map <;> apply ref_map
  apply cons_map
  · apply put_map
    apply dot_map
    · apply cast_map; apply ref_map
    · apply ref_map
  intro s; simp [run]

theorem carrydot_map (r : Rounding) (p : Plans) (c : Shape) : ExprMap r p (Program.carryDot c) := by
  unfold Program.carryDot
  apply dot_map <;> apply ref_map

theorem later_map (r : Rounding) (p : Plans) (c : Shape) : ListMap r p (Program.later c) := by
  unfold Program.later
  apply cons_map
  · apply put_map
    unfold Program.add
    apply add_map
    · apply ref_map
    · apply dot_map
      · apply ref_map
      · apply cast_map;apply ref_map
  apply cons_map
  · apply put_map
    unfold Program.add
    apply add_map
    · apply ref_map
    · apply carrydot_map
  intro s;simp [run]

theorem carry_map (r : Rounding) (p : Plans) (c : Shape) : ListMap r p [Program.put "b_h" (Program.carryDot c)] := by
  apply cons_map
  · exact put_map _ _ _ _ (carrydot_map _ _ _)
  intro s;simp [run]

theorem update_map (r : Rounding) (p : Plans) (c : Shape) (flag : Bool) : StepMap r p (Program.update c flag) := by
  intro s
  cases flag
  · simpa [Program.update,step,evalOp_unfold] using later_map r p c s
  · simp only [Program.update,step,evalOp_unfold,Option.bind_some,run]
    cases h : s.regs .nat [] "i"
    · simp [h,mapValue,numericEq,bop,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind]
    · next val =>
      simp [h,mapValue,numericEq,bop,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind]
      by_cases hz : val PUnit.unit = 0
      · simp only [hz,if_true]
        have hc := put_map r p "b_h" (Program.carryDot c) (carrydot_map r p c) s
        rw [←hc]
        cases step algebra (Program.put "b_h" (Program.carryDot c)) s <;> rfl
      · simp only [hz,if_false,←later_map r p c s]
        cases run algebra (Program.later c) s <;> rfl

theorem body_map (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool) : ListMap r p (Program.body c scale storeFlag ifcond) := by
  unfold Program.body
  apply append_map
  · apply append_map
    · apply append_map
      · apply pointers_map
      · apply cons_map
        · apply save_map
        · intro s;simp [run]
    · apply loads_map
  · apply cons_map
    · apply update_map
    · apply cons_map
      · apply store_map
      · intro s;simp [run]
#axiomsClean body_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
