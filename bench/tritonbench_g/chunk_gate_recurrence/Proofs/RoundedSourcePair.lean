import bench.tritonbench_g.chunk_gate_recurrence.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelProgram ProgramPair
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def model := RoundedKernelPair.backend

theorem add_commute (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) (a b : Ext) :
    (model r plans).binary p d .add a b=(model r plans).binary p d .add b a := by
  change r.apply _ p d (a.add b)=r.apply _ p d (b.add a)
  congr 1
  cases a <;> cases b <;> simp [Ext.add,add_comm]

theorem eval_update (r : Rounding) (plans : Plans) (carry incoming : RegName) (u : State Ext) :
    FP.Structural.evalOp (model r plans) (some .fp32) (KernelOps.update carry incoming) u =
      FP.Structural.evalOp (model r plans) (some .fp32) (rightUpdate carry incoming) u := by
  cases hc : u.regs .real [64,16] carry <;>
    cases hx : u.regs .real [64,16] incoming <;>
    cases hg : u.regs .real [] "d_i" <;>
    simp [KernelOps.update,rightUpdate,KernelOps.matrix,KernelOps.scalar,evalOp_unfold,hc,hx,hg,
      numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals funext j
  all_goals change (model r plans).binary (some .fp32) .real .add _ _ = (model r plans).binary (some .fp32) .real .add _ _
  all_goals apply add_commute

theorem assignment_step (r : Rounding) (plans : Plans) (out left right : RegName) (u : State Ext) :
    step (model r plans) (KernelOps.assign32 out (KernelOps.update left right)) u =
      step (model r plans) (KernelOps.assign32 out (rightUpdate left right)) u := by
  simp only [step,KernelOps.assign32,evalExpr,evalComputeOp]
  exact congrArg (fun (e : Option (Values Ext .real [64,16])) => e.bind (fun values=>some (u.setReg out .real [64,16] values))) (eval_update r plans left right u)

theorem assignment_safe (A : Algebra Ext) (bounds : RegionBounds) (out left right : RegName) (u : State Ext) :
    Safety.stepSafe A bounds (KernelOps.assign32 out (KernelOps.update left right)) u ∧
      Safety.stepSafe A bounds (KernelOps.assign32 out (rightUpdate left right)) u := by
  simp [KernelOps.assign32,KernelOps.update,rightUpdate,KernelOps.matrix,KernelOps.scalar,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem body_run_actual (r : Rounding) (plans : Plans)
    (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (u : State Ext) :
    run (model r plans) (body kind c s seed) u=
      run (model r plans) (candidateParts kind c s seed).body u := by
  simp only [body_original,body_candidate,run_append,run,assignment_step]

theorem body_safe_actual (r : Rounding) (plans : Plans) (bounds : RegionBounds)
    (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (u : State Ext) :
    Safety.traceSafeList (model r plans) bounds (body kind c s seed) u ↔
      Safety.traceSafeList (model r plans) bounds (candidateParts kind c s seed).body u := by
  simp only [body_original,body_candidate,List.append_assoc,List.cons_append,List.nil_append,
    Safety.traceSafeList_append,Safety.traceSafeList_cons,assignment_step,
    (assignment_safe (model r plans) bounds (carry kind) (carry kind) (incoming kind) _).1,
    (assignment_safe (model r plans) bounds (carry kind) (carry kind) (incoming kind) _).2,true_and]

theorem tail_run_actual (r : Rounding) (plans : Plans)
    (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (u : State Ext) :
    run (model r plans) (after kind c s seed) u =
      run (model r plans) (candidateParts kind c s seed).after u := by
  cases kind
  · rfl
  · simp only [tail_original,tail_candidate,run_append,run,assignment_step]

theorem tail_safe_actual (r : Rounding) (plans : Plans) (bounds : RegionBounds)
    (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (u : State Ext) :
    Safety.traceSafeList (model r plans) bounds (after kind c s seed) u ↔
      Safety.traceSafeList (model r plans) bounds (candidateParts kind c s seed).after u := by
  cases kind
  · rfl
  · simp only [tail_original,tail_candidate,List.append_assoc,List.cons_append,List.nil_append,
      Safety.traceSafeList_append,Safety.traceSafeList_cons,assignment_step,
      (assignment_safe (model r plans) bounds "Dacc" "Dacc" "DS_i" _).1,
      (assignment_safe (model r plans) bounds "Dacc" "Dacc" "DS_i" _).2,true_and]

theorem actual_range (r : Rounding) (plans : Plans) (kind : KernelProgram.Kind) (c : Shape)
    (s : SeedStrides) (seed : Bool) (stop stride : Nat) :
    ∀ start u, range (model r plans) "i" start stop stride (body kind c s seed) u =
      range (model r plans) "i" start stop stride (candidateParts kind c s seed).body u ∧
    ∀ bounds, Safety.rangeSafe (model r plans) bounds "i" start stop stride (body kind c s seed) u ↔
      Safety.rangeSafe (model r plans) bounds "i" start stop stride (candidateParts kind c s seed).body u := by
  intro start
  induction start using (measure (fun i=>stop-i)).wf.induction with
  | h cur ih =>
    intro u
    by_cases hz : stride=0
    · simp [range,Safety.rangeSafe_unfold,hz]
    by_cases hc : cur < stop
    · have next := ih (cur+stride) (by simp_wf;omega)
      constructor
      · rw [range,range]
        simp only [hz,hc,if_false,if_true,body_run_actual]
        cases he : run (model r plans) (candidateParts kind c s seed).body (u.setReg "i" .nat [] (fun _=>cur)) with
        | none=>rfl
        | some v=>exact (next v).1
      · intro bounds
        rw [Safety.rangeSafe_unfold,Safety.rangeSafe_unfold]
        simp only [hz,hc,if_false,if_true,body_safe_actual,body_run_actual]
        cases he : run (model r plans) (candidateParts kind c s seed).body (u.setReg "i" .nat [] (fun _=>cur)) with
        | none=>rfl
        | some v=>exact and_congr Iff.rfl ((next v).2 bounds)
    · simp [range,Safety.rangeSafe_unfold,hz,hc]

theorem actual_source (r : Rounding) (plans : Plans) (kind : KernelProgram.Kind) (c : Shape)
    (s : SeedStrides) (seed : Bool) (u : State Ext) :
    FP.Structural.exec (model r plans) (source kind c s seed) u =
      FP.Structural.exec (model r plans) (candidateSource kind c s seed) u ∧
    ∀ bounds,TraceSafe (model r plans) bounds (source kind c s seed) u ↔
      TraceSafe (model r plans) bounds (candidateSource kind c s seed) u := by
  let loopR := ComputeStmt.forRangeDyn "i" (.constNat 0)
    (.sub .nat .nil (.constNat c.N) (.constNat 1)) (.constNat 1) (candidateParts kind c s seed).body
  have hl : ∀ v, step (model r plans) (loop kind c s seed) v=step (model r plans) loopR v := by
    intro v
    simpa only [KernelProgram.loop,loopR,step,FP.Structural.evalOp,Option.bind_some,bind]
      using (actual_range r plans kind c s seed (c.N-1) 1 0 v).1
  have hs : ∀ b v, Safety.stepSafe (model r plans) b (loop kind c s seed) v ↔
      Safety.stepSafe (model r plans) b loopR v := by
    intro b v
    simpa only [KernelProgram.loop,loopR,Safety.stepSafe_unfold,Safety.safeOp_unfold,FP.Structural.evalOp,
      and_self,Option.bind_some,bind,forall_eq',and_true,true_and] using
      (actual_range r plans kind c s seed (c.N-1) 1 0 v).2 b
  constructor
  · change run (model r plans) (source kind c s seed).surfaceBody u=run (model r plans) (candidateSource kind c s seed).surfaceBody u
    rw [source_body,candidate_source_body]
    change run _ (before kind c s seed ++ [loop kind c s seed] ++ after kind c s seed) u =
      run _ (before kind c s seed ++ [loopR] ++ (candidateParts kind c s seed).after) u
    simp only [run_append,run,hl,funext (tail_run_actual r plans kind c s seed)]
  · intro bounds
    unfold TraceSafe
    rw [source_body,candidate_source_body]
    change Safety.traceSafeList _ bounds (before kind c s seed ++ [loop kind c s seed] ++ after kind c s seed) u ↔
      Safety.traceSafeList _ bounds (before kind c s seed ++ [loopR] ++ (candidateParts kind c s seed).after) u
    simp only [List.append_assoc,List.cons_append,List.nil_append,Safety.traceSafeList_append,Safety.traceSafeList_cons,hs,hl,tail_safe_actual]

#axiomsClean eval_update
#axiomsClean actual_source
end
end VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP
