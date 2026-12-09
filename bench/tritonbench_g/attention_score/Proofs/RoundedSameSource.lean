import bench.tritonbench_g.attention_score.Proofs.RoundedBindingGap

namespace VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Reused Geometry FPEngine
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private abbrev model (rnd : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf rnd plans) plans.sums
private def candidateParts (B D : Nat) (p : RealSource.Parameters) : Source.IntRange :=
  (Source.intRange? (RealSource.source B D p Bool.true).surfaceBody "start_m").getD
    ⟨[],.constInt 0,.constInt 0,.constNat 0,[],[]⟩

private def scaleStep (v : Bool) (B : Nat) : ComputeStmt :=
  .assign .real [B,B] "qk" (.compute (.alg .fp32
    (if v then .mul .real .scalarL (.ref .real [] "qk_scale") (.ref .real [B,B] "qk")
      else .mul .real .scalarR (.ref .real [B,B] "qk") (.ref .real [] "qk_scale"))))

private theorem body_split (B D : Nat) (p : RealSource.Parameters) :
    ∃ n : Nat,
      (parts B D p).body = (parts B D p).body.take n ++ [scaleStep Bool.false B] ++ (parts B D p).body.drop (n+1) ∧
      (candidateParts B D p).body = (parts B D p).body.take n ++ [scaleStep Bool.true B] ++ (parts B D p).body.drop (n+1) := by
  cases hm : p.evenM <;> cases hw : p.window <;> cases hc : p.complement
  all_goals first
    | exact ⟨4,rfl,rfl⟩
    | exact ⟨5,rfl,rfl⟩
    | exact ⟨6,rfl,rfl⟩
    | exact ⟨7,rfl,rfl⟩


private theorem mul_comm_ext (a b : Ext) : a.mul b=b.mul a := by
  cases a <;> cases b <;> simp [Ext.mul,Ext.isZero,Ext.positive,mul_comm,Bool.or_comm,Bool.beq_comm]

private theorem scale_run (rnd : Rounding) (plans : Plans) (B : Nat) (s : State Ext) :
    step (model rnd plans) (scaleStep Bool.false B) s=step (model rnd plans) (scaleStep Bool.true B) s := by
  have comm (x y : Ext) :
      (model rnd plans).binary (some .fp32) .real .mul x y=(model rnd plans).binary (some .fp32) .real .mul y x := by
    change rnd.apply none (some .fp32) .real (x.mul y)=rnd.apply none (some .fp32) .real (y.mul x)
    rw [mul_comm_ext]
  cases hq : s.regs .real [B,B] "qk" <;> cases hs : s.regs .real [] "qk_scale" <;>
    simp [scaleStep,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,ComputeDType.eraseDType,hq,hs]
  congr 1
  funext i
  apply comm

private theorem body_run (rnd : Rounding) (plans : Plans) (B D : Nat) (p : RealSource.Parameters) (s : State Ext) :
    run (model rnd plans) (parts B D p).body s=run (model rnd plans) (candidateParts B D p).body s := by
  obtain ⟨n,l,r⟩:=body_split B D p
  conv_lhs => rw [l]
  conv_rhs => rw [r]
  simp only [List.append_assoc, List.singleton_append,run_append,run,scale_run]

private theorem body_safe (rnd : Rounding) (plans : Plans) (B D : Nat) (p : RealSource.Parameters)
    (bounds : RegionBounds) (s : State Ext) :
    Safety.traceSafeList (model rnd plans) bounds (parts B D p).body s ↔
      Safety.traceSafeList (model rnd plans) bounds (candidateParts B D p).body s := by
  obtain ⟨n,l,r⟩:=body_split B D p
  conv_lhs => rw [l]
  conv_rhs => rw [r]
  have safe (s : State Ext) : Safety.stepSafe (model rnd plans) bounds (scaleStep Bool.false B) s ↔
      Safety.stepSafe (model rnd plans) bounds (scaleStep Bool.true B) s := by
    simp [scaleStep,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]
  simp only [List.append_assoc,List.singleton_append,Safety.traceSafeList_append,
    Safety.traceSafeList_cons,scale_run,safe]

private theorem range_congr (rnd : Rounding) (plans : Plans) (B D : Nat) (p : RealSource.Parameters)
    (start stop : Int) (stride : Nat) (s : State Ext) :
    rangeInt (model rnd plans) "start_m" start stop stride (parts B D p).body s =
      rangeInt (model rnd plans) "start_m" start stop stride (candidateParts B D p).body s ∧
    ∀ bounds,Safety.rangeIntSafe (model rnd plans) bounds "start_m" start stop stride (parts B D p).body s ↔
      Safety.rangeIntSafe (model rnd plans) bounds "start_m" start stop stride (candidateParts B D p).body s := by
  induction start using (measure (fun i:Int=>(stop-i).toNat)).wf.induction generalizing s with
  | h cur ih =>
    by_cases zero : stride=0
    · simp [rangeInt,Safety.rangeIntSafe_unfold,zero]
    by_cases inside : cur<stop
    · have less : (stop-(cur+stride:Int)).toNat<(stop-cur).toNat := by omega
      have next:=ih (cur+stride) less
      constructor
      · rw [rangeInt,rangeInt]
        simp only [zero,if_false,inside,if_true,body_run]
        cases h : run (model rnd plans) (candidateParts B D p).body
            (s.setReg "start_m" .int [] (fun _=>cur)) with
        | none=>rfl
        | some t=>exact (next t).1
      · intro bounds
        rw [Safety.rangeIntSafe_unfold,Safety.rangeIntSafe_unfold]
        simp only [zero,if_false,inside,if_true,body_run,body_safe]
        cases h : run (model rnd plans) (candidateParts B D p).body
            (s.setReg "start_m" .int [] (fun _=>cur)) with
        | none=>rfl
        | some t=>exact and_congr Iff.rfl ((next t).2 bounds)
    · simp [rangeInt,Safety.rangeIntSafe_unfold,zero,inside]

private theorem source_split (B D : Nat) (p : RealSource.Parameters) :
    let a:=parts B D p
    let b:=candidateParts B D p
    (FPEngine.kernel B D p).surfaceBody=a.before++[.forRangeInt "start_m" a.start a.stop a.stride a.body]++a.after ∧
      (RealSource.source B D p Bool.true).surfaceBody=a.before++[.forRangeInt "start_m" a.start a.stop a.stride b.body]++a.after := by
  cases hn : p.evenN <;> cases hm : p.evenM <;> cases hw : p.window <;> cases hc : p.complement
  all_goals exact ⟨rfl,rfl⟩

theorem same_source (rnd : Rounding) (plans : Plans) (c : Shape) (offset size : Int) (scale : ℝ)
    (window complement : Bool) (s : State Ext) :
    exec (model rnd plans) (VeriTile.Bench.Repairs.AttentionScoreTileChecked.kernel c offset size scale window complement) s =
      exec (model rnd plans) (scalarLeftKernel c offset size scale window complement) s := by
  rw [public_source c offset size scale window complement]
  let p:=Geometry.parameters c offset size scale window complement
  change run (model rnd plans) (FPEngine.kernel c.B c.D p).surfaceBody s=
    run (model rnd plans) (RealSource.source c.B c.D p Bool.true).surfaceBody s
  obtain ⟨l,r⟩:=source_split c.B c.D p
  rw [l,r]
  have step_eq (u : State Ext) :
      step (model rnd plans) (.forRangeInt "start_m" (parts c.B c.D p).start
        (parts c.B c.D p).stop (parts c.B c.D p).stride (parts c.B c.D p).body) u =
      step (model rnd plans) (.forRangeInt "start_m" (parts c.B c.D p).start
        (parts c.B c.D p).stop (parts c.B c.D p).stride (candidateParts c.B c.D p).body) u := by
    simp only [step]
    cases hx : evalOp (model rnd plans) none (parts c.B c.D p).start u <;>
      cases hy : evalOp (model rnd plans) none (parts c.B c.D p).stop u <;>
      cases hz : evalOp (model rnd plans) none (parts c.B c.D p).stride u <;>
      try simp only [hx,hy,hz,Option.bind_none,Option.bind_some]
    all_goals try rfl
    exact (range_congr rnd plans c.B c.D p _ _ _ u).1
  simp only [List.append_assoc,List.singleton_append,run_append,run,step_eq]


private theorem matching_order (rnd : Rounding) (plans : Plans) (c : Shape)
    (offset size : Int) (scale : ℝ) (window complement : Bool) (ps : List LaunchProgram) (s : State Ext) :
    runSchedule (ps.map fun p=>p.on (VeriTile.Bench.Repairs.AttentionScoreTileChecked.kernel c offset size scale window complement) (model rnd plans)) s =
      runSchedule (ps.map fun p=>p.on (scalarLeftKernel c offset size scale window complement) (model rnd plans)) s := by
  induction ps generalizing s with
  | nil=>rfl
  | cons a as ih=>
    simp only [List.map_cons,runSchedule]
    have eq := same_source rnd plans c offset size scale window complement
      ((a.on (scalarLeftKernel c offset size scale window complement) (model rnd plans)).initial s)
    change (a.on (VeriTile.Bench.Repairs.AttentionScoreTileChecked.kernel c offset size scale window complement) (model rnd plans)).run s =
      (a.on (scalarLeftKernel c offset size scale window complement) (model rnd plans)).run s at eq
    rw [eq]
    congr 1
    funext t
    exact ih t

theorem no_strong_refutation (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool) :
    ¬ ((original c offset size scale window complement).pair (candidate c offset size scale window complement)).Inequivalent := by
  intro claim
  obtain ⟨rnd,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  by_cases empty : RealInterface.empty c
  · have xeq : xs=[] := (serialization_nil_iff _).mp (by simpa [original,launches,empty] using hxs)
    subst xs
    have hy : Serialization ((candidate c offset size scale window complement).launches vals) [] := by
      simp only [candidate,launches,empty,if_pos]
      exact .nil
    obtain ⟨_,b,br,o,j,active,ne⟩:=rest [] hy
    change some s=some a at ar
    change some s=some b at br
    cases ar
    cases br
    exact ne rfl
  · have hx : Serialization [.ofAlgorithm
        (VeriTile.Bench.Repairs.AttentionScoreTileChecked.kernel c offset size scale window complement)
        ((WholeGrid.jobs c).map (RealInterface.launch c))] xs := by
      simpa [original,launches,empty] using hxs
    obtain ⟨ps,perm,eq⟩:=(serialization_launch _ _).mp hx
    let ys:=ps.map fun p=>(scalarLeftKernel c offset size scale window complement,p)
    have hy : Serialization ((candidate c offset size scale window complement).launches vals) ys := by
      simp only [candidate,launches,empty,if_false]
      exact (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
    obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
    have same : runSchedule (runs xs rnd plans) s=runSchedule (runs ys rnd plans) s := by
      rw [runs_eq_runsOn,runs_eq_runsOn,eq]
      simpa only [ys,runsOn,List.map_map,Function.comp_def] using
        matching_order rnd plans c offset size scale window complement ps s
    rw [ar,br] at same
    cases same
    exact ne rfl

#axiomsClean body_split
#axiomsClean same_source
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP
