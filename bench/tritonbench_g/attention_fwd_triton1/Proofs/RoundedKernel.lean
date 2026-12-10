import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetyBody
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem range_map (r : Rounding) (p : Plans) (code : List ComputeStmt) (hm : ListMap r p code)
    (start stop : Nat) (s : State (Term Ext)) :
    (range algebra "i" start stop 1 code s).map (S r p)=range (model r p) "i" start stop 1 code (S r p s) := by
  induction start using (measure (fun i : Nat=>stop-i)).wf.induction generalizing s with
  | h cur ih=>
    rw [range,range]
    by_cases h : cur<stop
    · simp only [Nat.one_ne_zero,if_false,h,if_true]
      have eq : (S r p s).setReg "i" .nat [] (fun _=>cur)=S r p (s.setReg "i" .nat [] (fun _=>cur)) := by simp only [S,mapState_setReg,mapValue];rfl
      rw [eq,←hm (s.setReg "i" .nat [] (fun _=>cur))]
      cases hr : run algebra code (s.setReg "i" .nat [] (fun _=>cur)) with
      | none=>rfl
      | some t=>exact ih (cur+1) (by simp_wf;omega) t
    · simp [h]

theorem range_safe_map (r : Rounding) (p : Plans) (code : List ComputeStmt) (hm : ListMap r p code) (hs : ListSafeMap r p code)
    (start stop : Nat) (s : State (Term Ext)) (bounds : RegionName→Nat)
    (safe : Safety.rangeSafe algebra bounds "i" start stop 1 code s) :
    Safety.rangeSafe (model r p) bounds "i" start stop 1 code (S r p s) := by
  induction start using (measure (fun i : Nat=>stop-i)).wf.induction generalizing s with
  | h cur ih=>
    rw [Safety.rangeSafe_unfold] at safe ⊢
    by_cases h : cur<stop
    · simp only [Nat.one_ne_zero,if_false,h,if_true] at safe ⊢
      have sb:=hs bounds (s.setReg "i" .nat [] (fun _=>cur)) safe.1
      refine ⟨by simpa [mapValue] using sb,?_⟩
      have same : run (model r p) code ((S r p s).setReg "i" .nat [] (fun _=>cur))=
          (run algebra code (s.setReg "i" .nat [] (fun _=>cur))).map (S r p) := by
        simpa [mapValue] using (hm (s.setReg "i" .nat [] (fun _=>cur))).symm
      rw [same]
      cases hr : run algebra code (s.setReg "i" .nat [] (fun _=>cur)) with
      | none=>trivial
      | some t=>exact ih (cur+1) (by simp_wf;omega) t (by simpa [hr] using safe.2)
    · simp [h]

theorem kernel_map (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool) (s : State (Term Ext)) :
    (FP.Structural.exec algebra (Program.kernel c scale storeFlag ifcond) s).map (S r p)=
      FP.Structural.exec (model r p) (Program.kernel c scale storeFlag ifcond) (S r p s) := by
  rw [Program.quoted]
  change (run algebra (Program.code c scale storeFlag ifcond) s).map (S r p)=
    run (model r p) (Program.code c scale storeFlag ifcond) (S r p s)
  let init := SharedLoop.initial c (s.pids 0) s
  have hi : S r p init=((S r p s).setReg "i_bh" .int [] (fun _=>(s.pids 0:Int))).setReg "b_h" .real [c.D,c.D] (fun _=>(model r p).literal (some .fp32) .real 0) := by
    simp only [S,init,SharedLoop.initial,mapState_setReg,mapValue,TermBody.num,evalTerm,id_eq]
  have h1 : run algebra (Program.code c scale storeFlag ifcond) s=
      range algebra "i" 0 c.chunks 1 (Program.body c scale storeFlag ifcond) init := by
    simp [Program.code,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,init,SharedLoop.initial,TermBody.num,algebra]
    change (range algebra "i" 0 c.chunks 1 (Program.body c scale storeFlag ifcond) init).bind some = range algebra "i" 0 c.chunks 1 (Program.body c scale storeFlag ifcond) init
    cases range algebra "i" 0 c.chunks 1 (Program.body c scale storeFlag ifcond) init <;> rfl
  have h2 : run (model r p) (Program.code c scale storeFlag ifcond) (S r p s)=
      range (model r p) "i" 0 c.chunks 1 (Program.body c scale storeFlag ifcond) (S r p init) := by
    rw [hi]
    simp [Program.code,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,S,mapState]
    change (range (model r p) "i" 0 c.chunks 1 (Program.body c scale storeFlag ifcond)
      (((S r p s).setReg "i_bh" .int [] (fun _=>(s.pids 0:Int))).setReg "b_h" .real [c.D,c.D] (fun _=>(model r p).literal (some .fp32) .real 0))).bind some = _
    exact (by intro (o : Option (State Ext));cases o <;> rfl : ∀ o : Option (State Ext), o.bind some=o) _

  rw [h1,h2]
  exact range_map r p _ (body_map r p c scale storeFlag ifcond) 0 c.chunks init

theorem kernel_safe_map (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool) (s : State (Term Ext)) (bounds : RegionName→Nat)
    (hs : TraceSafe algebra bounds (Program.kernel c scale storeFlag ifcond) s) :
    TraceSafe (model r p) bounds (Program.kernel c scale storeFlag ifcond) (S r p s) := by
  rw [Program.quoted] at hs ⊢
  let init := SharedLoop.initial c (s.pids 0) s
  have hi : S r p init=((S r p s).setReg "i_bh" .int [] (fun _=>(s.pids 0:Int))).setReg "b_h" .real [c.D,c.D] (fun _=>(model r p).literal (some .fp32) .real 0) := by
    simp only [S,init,SharedLoop.initial,mapState_setReg,mapValue,TermBody.num,evalTerm,id_eq]
  change Safety.traceSafeList algebra bounds (Program.code c scale storeFlag ifcond) s at hs
  change Safety.traceSafeList (model r p) bounds (Program.code c scale storeFlag ifcond) (S r p s)
  unfold Program.code at hs ⊢
  rw [Safety.traceSafeList_cons] at hs
  have hs1 := hs.2 (s.setReg "i_bh" .int [] (fun _=>(s.pids 0:Int))) (by simp [step,evalExpr,evalOp_unfold])
  rw [Safety.traceSafeList_cons] at hs1
  have hs2 := hs1.2 init (by simp [init,SharedLoop.initial,step,evalExpr,evalComputeOp,evalOp_unfold,TermBody.num,algebra];rfl)
  rw [Safety.traceSafeList_cons] at hs2
  have hsafe := hs2.1
  rw [Safety.stepSafe_unfold] at hsafe
  apply Safety.traceSafeList_cons_of_step (t:=(S r p s).setReg "i_bh" .int [] (fun _=>(s.pids 0:Int)))
  · simp only [Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold]
  · simp [step,evalExpr,evalOp_unfold,mapState]
  apply Safety.traceSafeList_cons_of_step (t:=S r p init)
  · simp only [Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]
  · rw [hi]
    simp [step,evalExpr,evalComputeOp,evalOp_unfold]
    rfl
  apply Safety.traceSafeList_cons_intro ?_ (fun t _=>Safety.traceSafeList_nil _ _ _)
  rw [Safety.stepSafe_unfold]
  exact range_safe_map r p _ (body_map r p c scale storeFlag ifcond) (body_safe_map r p c scale storeFlag ifcond) 0 c.chunks init bounds hsafe
#axiomsClean kernel_map
#axiomsClean kernel_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
