import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedConnection
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source Whole
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private def prg (p : Parameters) (pid : Whole.Program) : LaunchProgram :=
  {clearRegisters:=Bool.true,pids:=ids pid,numPids:=some (dimensions (grid p))}
private def inv (M : Algebra Ext) (k : ComputeKernel) (p : Parameters) (pid : Whole.Program) : Invocation Ext :=
  (prg p pid).on k M

private theorem serial (p : Parameters) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [launch k p] xs) :
    ∃ ids : List Whole.Program,ids.Perm (programs (grid p)) ∧ xs=ids.map (fun pid=>(k,prg p pid)) := by
  exact serialization_mapped k (programs (grid p)) (prg p) (fun g=>(g.pids 0,g.pids 1,g.pids 2))
    (fun pid=>by rcases pid with ⟨a,b,c⟩;rfl) xs h

private theorem transport (r : Rounding) (plans : Plans) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (Source.kernel p) p)) s =
      runSchedule (work.map (IO.launch (adapted r plans) (actualDot r plans) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv (model r plans) (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (IO.launch (adapted r plans) (actualDot r plans) p)) s :=
  schedule_congruence (inv (model r plans) (Source.kernel p) p) (IO.launch (adapted r plans) (actualDot r plans) p)
    (fun pid t=>(source_congr r plans p (start (grid p) pid t)).1)
    (fun pid t b=>(source_congr r plans p (start (grid p) pid t)).2 b) work s

private theorem same (M : Algebra Ext) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv M (Source.kernel p) p)) s =
      runSchedule (work.map (inv M (PairConnection.kernel p) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv M (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (inv M (PairConnection.kernel p) p)) s :=
  schedule_congruence (inv M (Source.kernel p) p) (inv M (PairConnection.kernel p) p)
    (fun pid t=>(PairConnection.source_pair M p).run (start (grid p) pid t))
    (fun pid t b=>(PairConnection.source_pair M p).safe b (start (grid p) pid t)) work s

private theorem frame (p : Parameters) (vals : (IO.FP.io p).Inputs) (s t : State Ext)
    (h : ∀ rg off,rg≠p.Out ∨ ¬Footprint p off → t.mem rg off=s.mem rg off) :
    (IO.FP.io p).Frame vals s t := by
  intro r off outside
  apply h r off
  by_cases region : r=p.Out
  · right
    intro footprint
    obtain ⟨b,hb,h,hh,n,hn,d,hd,address⟩:=footprint
    have miss:=outside.1 (0 : Fin 1) (⟨b,hb⟩,⟨h,hh⟩,⟨n,hn⟩,⟨d,hd⟩,()) trivial
    exact miss.elim (fun ne=>ne region) (fun ne=>ne address)
  · exact Or.inl region

theorem complete (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨a,ap,ae⟩:=serial p (Source.kernel p) xs hxs
  obtain ⟨b,bp,be⟩:=serial p (PairConnection.kernel p) ys hys
  let M:=adapted r plans
  let D:=actualDot r plans
  have le : runs xs r plans=a.map (inv (model r plans) (Source.kernel p) p) := by
    rw [runs_eq_runsOn,ae]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have re : runs ys r plans=b.map (inv (model r plans) (PairConnection.kernel p) p) := by
    rw [runs_eq_runsOn,be]; simp [runsOn,List.map_map,Function.comp_def,inv]
  rw [le,re]
  have ls:=IOBinding.schedule_safe M D p a id (fun _=>id) vals bounds inb a (fun pid h=>ap.subset h) s
  have rs:=IOBinding.schedule_safe M D p b id (fun _=>id) vals bounds inb b (fun pid h=>bp.subset h) s
  have lm:=transport r plans p a s
  have rm:=transport r plans p b s
  have peer:=same (model r plans) p b s
  obtain ⟨fa,ra,va,af⟩:=Kernel.grid_result (fun _=>M) (fun _=>D) p (RawKernel.storage p adm) s a ap.symm
  obtain ⟨fb,rb,vb,bf⟩:=Kernel.grid_result (fun _=>M) (fun _=>D) p (RawKernel.storage p adm) s b bp.symm
  refine ⟨(lm.2 bounds).mpr ls,(peer.2 bounds).mp ((rm.2 bounds).mpr rs),fa,fb,
    lm.1.trans ((IOBinding.run_eq M D p a s).trans ra),peer.1.symm.trans (rm.1.trans ((IOBinding.run_eq M D p b s).trans rb)),
    ?_,frame p vals s fa af,frame p vals s fb bf⟩
  intro o j active
  have ho : o=(0:Fin 1):=Fin.eq_zero o
  subst o
  change mapCell id (fa.mem p.Out (logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val)) =
    mapCell id (fb.mem p.Out (logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))
  rw [va _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt,
    vb _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt]
#axiomsClean complete
end
end VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
