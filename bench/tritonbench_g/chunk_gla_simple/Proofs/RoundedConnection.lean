import bench.tritonbench_g.chunk_gla_simple.Proofs.RoundedBackend
namespace VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Host
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private def ieeeDot (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) : Values Ext .real [m,n] :=
  dotValues r (some .fp32) ⟨id,none,none,.real⟩ plans.dots [] a b none

def dots (r : Rounding) (plans : Plans) (c : Shape) : Typed.Dots (adapted r plans) c := {
  qh := ieeeDot r plans
  qk := ieeeDot r plans
  sv := ieeeDot r plans
  qh_eq := fun _ _=>rfl
  qk_eq := fun _ _=>rfl
  sv_eq := fun _ _=>rfl }

private def Cong (r : Rounding) (plans : Plans) (code : List ComputeStmt) : Prop :=
  ∀ s, run (model r plans) code s=run (engine (adapted r plans)) code s ∧
    ∀ bounds,Safety.traceSafeList (model r plans) bounds code s ↔
      Safety.traceSafeList (engine (adapted r plans)) bounds code s

private theorem conc (r : Rounding) (plans : Plans) (c d : List ComputeStmt)
    (hc : Cong r plans c) (hd : Cong r plans d) : Cong r plans (c++d) := by
  intro s
  exact append_backend_congruence (model r plans) (engine (adapted r plans)) c d
    (fun t=>(hc t).1) (fun t=>(hd t).1) (fun b t=>(hc t).2 b) (fun b t=>(hd t).2 b) s

private theorem loop_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) :
    Cong r plans [.forRangeInt "i_k" (Typed.parts c scale).start (Typed.parts c scale).stop
      (Typed.parts c scale).stride (Typed.parts c scale).body] := by
  intro s
  let M := model r plans
  let A := engine (adapted r plans)
  have ha : (Typed.parts c scale).start = .constInt 0 := rfl
  have hb : (Typed.parts c scale).stop = .castNatToInt (.div .nat .nil
      (.sub .nat .nil (.add .nat .nil (.constNat c.K) (.constNat c.BK)) (.constNat 1)) (.constNat c.BK)) := rfl
  have hd : (Typed.parts c scale).stride = .constNat 1 := rfl
  have h := rangeInt_backend_congruence M A "i_k" 0 (((c.K+c.BK-1)/c.BK : Nat) : Int) 1
    (Typed.parts c scale).body (body_congr r plans c scale) (fun b t=>body_safe_congr r plans c scale t b) s
  constructor
  · change run M _ s=run A _ s
    simp only [run,step,ha,hb,hd,evalOp_unfold,numeric,bop,Option.bind_some,Option.bind]
    exact congrArg (fun v : Option (State Ext)=>v.bind some) h.1
  · intro bounds
    change Safety.traceSafeList M bounds _ s ↔ Safety.traceSafeList A bounds _ s
    simpa only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,
      Safety.stepSafe_unfold,ha,hb,hd,Safety.safeOp_unfold,evalOp_unfold,numeric,bop,Option.bind_some,Option.bind,true_and] using h.2 bounds

theorem source_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) :
    exec (model r plans) (kernel c scale) s=exec (engine (adapted r plans)) (kernel c scale) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (kernel c scale) s ↔
      TraceSafe (engine (adapted r plans)) bounds (kernel c scale) s := by
  have h : Cong r plans (kernel c scale).surfaceBody := by
    rw [Typed.source_parts]
    apply conc
    · apply conc
      · exact fun t=>⟨prefix_congr r plans c scale t,fun b=>prefix_safe_congr r plans c scale t b⟩
      · exact loop_congr r plans c scale
    · exact fun t=>⟨tail_congr r plans c scale t,fun b=>tail_safe_congr r plans c scale t b⟩
  exact h s

#axiomsClean dots
#axiomsClean source_congr
end
end VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
