import bench.tritonbench_g.diag_ssm_triton.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.DiagSsmTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.DiagSsmTriton
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def stageBlock : Stage → Nat
  | .forward _ p=>p.B
  | .backward _ p=>p.B

def sourceFor (cand : Bool) (s : Stage) (length : Nat) : ComputeKernel :=
  match s with
  | .forward complex p => if complex then
      if cand then Kernels.complexForwardIndexCommuted p.s p.x p.y p.l length p.batch p.dim p.B
      else Kernels.complexForwardTyped p.s p.x p.y p.l length p.batch p.dim p.B
    else if cand then Kernels.forwardIndexCommuted p.s p.x p.l p.y length p.batch p.dim p.B
      else Kernels.forwardTyped p.s p.x p.l p.y length p.batch p.dim p.B
  | .backward complex p => if complex then
      if cand then Kernels.complexBackwardIndexCommuted p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B
      else Kernels.complexBackwardTyped p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B
    else if cand then Kernels.backwardIndexCommuted p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B
      else Kernels.backwardTyped p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B

def site (cand : Bool) (B : Nat) : ComputeStmt :=
  let a : Op .int [] := .castNatToInt (.programId 0)
  let b : Op .int [] := .castNatToInt (.constNat B)
  .assign .int [] "col_idx" (.alg (if cand then .mul .int .nil b a else .mul .int .nil a b))

theorem source_split (cand : Bool) (s : Stage) (length : Nat) :
    (sourceFor cand s length).surfaceBody =
      (sourceFor Bool.false s length).surfaceBody.take 3 ++ [site cand (stageBlock s)] ++
        (sourceFor Bool.false s length).surfaceBody.drop 4 := by
  cases cand <;> cases s <;> rename_i complex _ <;> cases complex <;> rfl

theorem site_run (A : Algebra Ext) (B : Nat) (u : State Ext) :
    run A [site Bool.false B] u=run A [site Bool.true B] u := by
  simp [site,run,step,evalExpr,evalOp_unfold,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.mul_comm,Option.bind,pure,bind]
  congr 1
  funext j
  exact Int.mul_comm _ _

theorem site_safe (A : Algebra Ext) (b : RegionBounds) (cand : Bool) (B : Nat) (u : State Ext) :
    Safety.traceSafeList A b [site cand B] u := by
  rw [Safety.traceSafeList_cons]
  constructor
  · cases cand <;> simp [site,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold]
  · intro _ _;exact Safety.traceSafeList_nil _ _ _

theorem source_pair (A : Algebra Ext) (s : Stage) (length : Nat) (u : State Ext) :
    FP.Structural.exec A (sourceFor Bool.false s length) u=FP.Structural.exec A (sourceFor Bool.true s length) u ∧
    ∀ b,TraceSafe A b (sourceFor Bool.false s length) u ↔ TraceSafe A b (sourceFor Bool.true s length) u := by
  constructor
  · change run A (sourceFor Bool.false s length).surfaceBody u=run A (sourceFor Bool.true s length).surfaceBody u
    rw [source_split Bool.false,source_split Bool.true]
    simp only [run_append,site_run]
  · intro b
    change Safety.traceSafeList A b (sourceFor Bool.false s length).surfaceBody u ↔
      Safety.traceSafeList A b (sourceFor Bool.true s length).surfaceBody u
    rw [source_split Bool.false,source_split Bool.true]
    simp only [Safety.traceSafeList_append,run_append,site_run,site_safe]

theorem complete (A : Algebra Ext) (s : Stage) (length : Nat) (u : State Ext) :
    ∃ t,∀ cand,FP.Structural.exec A (sourceFor cand s length) u=some t := by
  have success : ∃ t,FP.Structural.exec A (sourceFor Bool.false s length) u=some t := by
    cases s with
    | forward complex p =>
      cases complex
      · exact FPExecution.forward_success A p.s p.x p.l p.y length p.batch p.dim p.B u
      · exact FPExecution.complexForward_success A p.s p.x p.y p.l length p.batch p.dim p.B u
    | backward complex p =>
      cases complex
      · exact FPExecution.backward_success A p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B u
      · exact FPExecution.complexBackward_success A p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B u
  obtain ⟨t,h⟩:=success
  refine ⟨t,?_⟩
  intro cand
  cases cand
  · exact h
  · exact (source_pair A s length u).1.symm.trans h

theorem no_strong_refutation (s : Stage) (length pid : Nat) :
    ¬ ((original s length pid).pair (candidate s length pid)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a:=sourceFor Bool.false s length
  let z:=sourceFor Bool.true s length
  let g:LaunchProgram:={pids:=axis0 pid}
  have hx : xs=[(a,g)] := by
    apply (RoundedKernelPair.serialization_one_program _ _ _).mp
    cases s <;> rename_i complex _ <;> cases complex <;> exact hxs
  have hy : Serialization ((candidate s length pid).launches vals) [(z,g)] := by
    cases s <;> rename_i complex _ <;> cases complex <;>
      exact (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) z ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some
    rw [(source_pair (RoundedKernelPair.backend r plans) s length _).1]
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean source_pair
#axiomsClean complete
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.DiagSsmTriton.RoundedFP
