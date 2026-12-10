import bench.tritonbench_g.attention_fwd_triton2.Proofs.RoundedConnection
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source Whole Machine Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def prg (p : Parameters) (pid : Whole.Program) : LaunchProgram :=
  {clearRegisters:=Bool.true,pids:=ids pid,numPids:=some (dimensions (grid p))}
private def inv (M : Algebra Ext) (k : ComputeKernel) (p : Parameters) (pid : Whole.Program) : Invocation Ext :=
  (prg p pid).on k M

private theorem serial (p : Parameters) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization [launch k p] xs) :
    ∃ work : List Whole.Program,work.Perm (programs (grid p)) ∧ xs=work.map (fun pid=>(k,prg p pid)) := by
  apply serialization_mapped k (programs (grid p)) (prg p) (fun g => (g.pids 0,g.pids 1,g.pids 2))
    (fun pid => by rcases pid with ⟨a,b,c⟩;rfl)
  exact hx

private theorem model_match (r : Rounding) (plans : Plans) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (Source.kernel p) p)) s =
      runSchedule (work.map (Interface.invocation (adapted r plans) (actualDot r plans) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv (model r plans) (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (Interface.invocation (adapted r plans) (actualDot r plans) p)) s :=
  schedule_congruence (inv (model r plans) (Source.kernel p) p) (Interface.invocation (adapted r plans) (actualDot r plans) p)
    (fun pid t=>(source_congr r plans p (start (grid p) pid t)).1)
    (fun pid t bounds=>(source_congr r plans p (start (grid p) pid t)).2 bounds) work s

private theorem same (M : Algebra Ext) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv M (Source.kernel p) p)) s=runSchedule (work.map (inv M (Pair.kernel p) p)) s ∧
    ∀ bounds,ScheduleSafe bounds (work.map (inv M (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (inv M (Pair.kernel p) p)) s :=
  schedule_congruence (inv M (Source.kernel p) p) (inv M (Pair.kernel p) p)
    (fun pid t=>Pair.kernel_run M p (start (grid p) pid t))
    (fun pid t bounds=>Pair.kernel_safe M bounds p (start (grid p) pid t)) work s

theorem complete (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨⟨bases,dom⟩,sep⟩:=adm
  obtain ⟨left,lp,le⟩:=serial p (Source.kernel p) xs hxs
  obtain ⟨right,rp,re⟩:=serial p (Pair.kernel p) ys hys
  let A:=adapted r plans
  let D:=actualDot r plans
  have lh : runs xs r plans=left.map (inv (model r plans) (Source.kernel p) p) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rh : runs ys r plans=right.map (inv (model r plans) (Pair.kernel p) p) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,inv]
  rw [lh,rh]
  have bind : (IO.FP.io p).InputBinding vals s := ProgramIO.InputCells.toInputBinding cells
  have limpl : (Interface.io A D p id (fun _=>id) left).Implements (IOResults.formula A D p id (fun _=>id)) :=
    IOResults.implements A D p bases dom sep id (fun _=>id) left lp.symm
  have rimpl : (Interface.io A D p id (fun _=>id) right).Implements (IOResults.formula A D p id (fun _=>id)) :=
    IOResults.implements A D p bases dom sep id (fun _=>id) right rp.symm
  obtain ⟨ls,a,ar,aval,af⟩:=limpl vals trivial bounds inb s bind
  obtain ⟨rs,b,br,bval,bf⟩:=rimpl vals trivial bounds inb s bind
  have lm:=model_match r plans p left s
  have rm:=model_match r plans p right s
  have peer:=same (model r plans) p right s
  refine ⟨(lm.2 bounds).mpr ls,(peer.2 bounds).mp ((rm.2 bounds).mpr rs),
    a,b,lm.1.trans ar,peer.1.symm.trans (rm.1.trans br),?_,af,bf⟩
  intro o j act
  have ho : o=(0 : Fin 1) := Fin.eq_zero o
  subst o
  exact (aval (0 : Fin 1) j act).trans (bval (0 : Fin 1) j act).symm

#axiomsClean complete
end
end VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
