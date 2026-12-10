import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedConnection
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source Whole AttentionIO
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

private theorem original_match (r : Rounding) (plans : Plans) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (Source.kernel p) p)) s =
      runSchedule (work.map (AttentionIO.invocation (adapted r plans) (actualDot r plans) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv (model r plans) (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (AttentionIO.invocation (adapted r plans) (actualDot r plans) p)) s :=
  schedule_congruence (inv (model r plans) (Source.kernel p) p) (AttentionIO.invocation (adapted r plans) (actualDot r plans) p)
    (fun pid t=>(source_congr r plans p (start (grid p) pid t)).1)
    (fun pid t bounds=>(source_congr r plans p (start (grid p) pid t)).2 bounds) work s

private theorem candidate_match (r : Rounding) (plans : Plans) (p : Parameters) (work : List Whole.Program) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (HoistedSource.kernel p) p)) s =
      runSchedule (work.map (HoistedIO.invocation (adapted r plans) (actualDot r plans) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv (model r plans) (HoistedSource.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (HoistedIO.invocation (adapted r plans) (actualDot r plans) p)) s :=
  schedule_congruence (inv (model r plans) (HoistedSource.kernel p) p) (HoistedIO.invocation (adapted r plans) (actualDot r plans) p)
    (fun pid t=>(hoisted_congr r plans p (start (grid p) pid t)).1)
    (fun pid t bounds=>(hoisted_congr r plans p (start (grid p) pid t)).2 bounds) work s

private theorem frame (p : Parameters) (vals : (IO.FP.io p).Inputs) (s t : State Ext)
    (hf : ∀ reg off,reg≠p.Out ∨ ¬Footprint p off → t.mem reg off=s.mem reg off) : (IO.FP.io p).Frame vals s t := by
  intro reg off outside
  apply hf reg off
  apply exterior p reg off
  intro j
  exact outside.1 (0 : Fin 1) j trivial

theorem complete (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨sep,inj⟩:=adm
  obtain ⟨left,lp,le⟩:=serial p (Source.kernel p) xs hxs
  obtain ⟨right,rp,re⟩:=serial p (HoistedSource.kernel p) ys hys
  let A:=adapted r plans
  let D:=actualDot r plans
  have lh : runs xs r plans=left.map (inv (model r plans) (Source.kernel p) p) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rh : runs ys r plans=right.map (inv (model r plans) (HoistedSource.kernel p) p) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,inv]
  rw [lh,rh]
  have input : ∀ i j,inputAddress p i j<bounds (inputChannels p)[i].buf :=
    fun i j=>inb.2.1 i j trivial
  have output : ∀ j : DataLane p,dataAddress p.o j<bounds p.Out := fun j=>inb.2.2.1 (0 : Fin 1) j trivial
  have lm := original_match r plans p left s
  have rm := candidate_match r plans p right s
  obtain ⟨a,ar,aval,af⟩ := RawKernel.grid_result (fun _=>A) (fun _=>D) p sep inj s left lp.symm
  obtain ⟨b,br,bval,bf⟩ := HoistedWhole.grid_result (fun _=>A) (fun _=>D) p sep inj s right rp.symm
  refine ⟨(lm.2 bounds).mpr (AttentionIO.schedule_safe A D p left (fun i h=>lp.subset h) bounds input output s),
    (rm.2 bounds).mpr (HoistedIO.schedule_safe A D p right (fun i h=>rp.subset h) bounds input output s),
    a,b,lm.1.trans ((AttentionIO.schedule_run A D p left s).trans ar),
    rm.1.trans ((HoistedIO.schedule_run A D p right s).trans br),?_,frame p vals s a af,frame p vals s b bf⟩
  intro o j active
  fin_cases o
  change mapCell id (a.mem p.Out (logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))=
    mapCell id (b.mem p.Out (logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))
  rw [aval _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt,
    bval _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt]

#axiomsClean complete
end
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
