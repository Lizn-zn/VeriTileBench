import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedConnection
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt ChunkDeltaFwd Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private def prg (p : Parameters) (pid : PID) : LaunchProgram :=
  {clearRegisters:=Bool.true,
   pids:=fun ax=>match ax with | 0=>0 | 1=>pid.1 | _=>pid.2,
   numPids:=some (fun ax=>match ax with | 0=>1 | 1=>VeriTile.Bench.Repairs.ChunkGlaFwd.Geometry.ceilDiv p.V p.BV | _=>p.B*p.H)}

private def inv (M : Algebra Ext) (k : ComputeKernel) (p : Parameters) (pid : PID) : Invocation Ext := (prg p pid).on k M

private theorem serial (p : Parameters) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [KernelLaunch.ofJobs k (jobs p)] xs) :
    ∃ ids : List PID,ids.Perm (grid p) ∧ xs=ids.map (fun pid=>(k,prg p pid)) := by
  apply serialization_mapped k (grid p) (prg p) (fun g=>(g.pids 1,g.pids 2)) (fun pid=>by rcases pid with ⟨a,b⟩;rfl)
  simpa only [KernelLaunch.ofJobs,jobs,List.map_map,Function.comp_def] using h

private theorem transport (r : Rounding) (plans : Plans) (p : Parameters) (work : List PID) (s : State Ext) :
    runSchedule (work.map (inv (model r plans) (kernel p) p)) s =
      runSchedule (work.map (invocation (model r plans) (actualDot r plans) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv (model r plans) (kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (invocation (model r plans) (actualDot r plans) p)) s :=
  schedule_congruence (inv (model r plans) (kernel p) p) (invocation (model r plans) (actualDot r plans) p)
    (fun pid t=>(source_congr r plans p ((inv (model r plans) (kernel p) p pid).initial t)).1)
    (fun pid t b=>(source_congr r plans p ((inv (model r plans) (kernel p) p pid).initial t)).2 b) work s

private theorem same (M : Algebra Ext) (p : Parameters) (work : List PID) (s : State Ext) :
    runSchedule (work.map (inv M (kernel p) p)) s =
      runSchedule (work.map (inv M (chunk_delta_rule_fwd_kernel_h_address_foldKernel p) p)) s ∧
    ∀ bounds, ScheduleSafe bounds (work.map (inv M (kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (inv M (chunk_delta_rule_fwd_kernel_h_address_foldKernel p) p)) s :=
  schedule_congruence (inv M (kernel p) p) (inv M (chunk_delta_rule_fwd_kernel_h_address_foldKernel p) p)
    (fun pid t=>(PairSource.complete M p).runs _)
    (fun pid t b=>(PairSource.complete M p).safe b _) work s

/-- The actual rounded pair over both independent grid serializations. -/
theorem complete (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_equivalent R (p:=original p) (q:=candidate p) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨a,ap,ae⟩:=serial p (kernel p) xs hxs
  obtain ⟨b,bp,be⟩:=serial p (chunk_delta_rule_fwd_kernel_h_address_foldKernel p) ys hys
  let M:=model r plans
  let D:=actualDot r plans
  have le : runs xs r plans=a.map (inv M (kernel p) p) := by
    rw [runs_eq_runsOn,ae]; simp [runsOn,List.map_map,Function.comp_def,inv,M]
  have re : runs ys r plans=b.map (inv M (chunk_delta_rule_fwd_kernel_h_address_foldKernel p) p) := by
    rw [runs_eq_runsOn,be]; simp [runsOn,List.map_map,Function.comp_def,inv,M]
  rw [le,re]
  have aa:=transport r plans p a s
  have bb:=transport r plans p b s
  have pair:=same M p b s
  have sa:=IOSafety.schedule M D p adm a ap id id vals bounds inb s
  have sb:=IOSafety.schedule M D p adm b bp id id vals bounds inb s
  obtain ⟨fa,ra,ma,_⟩:=GridSchedule.executes M D p a s.mem s (SameInputs.refl s.mem)
  obtain ⟨fb,rb,mb,_⟩:=GridSchedule.executes M D p b s.mem s (SameInputs.refl s.mem)
  have ha : GridSpec M D p adm s.mem s.mem fa.mem := by
    rw [ma]; exact grid_spec M D p adm a ap s.mem s.mem
  have hb : GridSpec M D p adm s.mem s.mem fb.mem := by
    rw [mb]; exact grid_spec M D p adm b bp s.mem s.mem
  refine ⟨(aa.2 bounds).mpr sa,(pair.2 bounds).mp ((bb.2 bounds).mpr sb),fa,fb,aa.1.trans ra,
    pair.1.symm.trans (bb.1.trans rb),?_,?_,?_⟩
  · intro port j active
    change Fin 3 at port
    fin_cases port
    · change mapCell id (fa.mem "history" (((j.1.val*p.NT+j.2.1.val)*p.K+j.2.2.1.val)*p.V+j.2.2.2.1.val)) =
        mapCell id (fb.mem "history" (((j.1.val*p.NT+j.2.1.val)*p.K+j.2.2.1.val)*p.V+j.2.2.2.1.val))
      rw [ha.history j.1.val j.1.isLt j.2.1.val j.2.1.isLt j.2.2.1.val j.2.2.1.isLt j.2.2.2.1.val j.2.2.2.1.isLt,
        hb.history j.1.val j.1.isLt j.2.1.val j.2.1.isLt j.2.2.1.val j.2.2.1.isLt j.2.2.2.1.val j.2.2.2.1.isLt]
    · change mapCell id (fa.mem "corrected" ((j.1.val*p.T+j.2.1.val)*p.V+j.2.2.1.val)) =
        mapCell id (fb.mem "corrected" ((j.1.val*p.T+j.2.1.val)*p.V+j.2.2.1.val))
      rw [ha.corrected j.1.val j.1.isLt j.2.1.val j.2.1.isLt j.2.2.1.val j.2.2.1.isLt,
        hb.corrected j.1.val j.1.isLt j.2.1.val j.2.1.isLt j.2.2.1.val j.2.2.1.isLt]
    · change mapCell id (fa.mem "final" ((j.1.val*p.K+j.2.1.val)*p.V+j.2.2.1.val)) =
        mapCell id (fb.mem "final" ((j.1.val*p.K+j.2.1.val)*p.V+j.2.2.1.val))
      rw [ha.final active j.1.val j.1.isLt j.2.1.val j.2.1.isLt j.2.2.1.val j.2.2.1.isLt,
        hb.final active j.1.val j.1.isLt j.2.1.val j.2.1.isLt j.2.2.1.val j.2.2.1.isLt]
  · intro reg off outside
    exact ha.frame reg off (IOBinding.outside M D p a id id vals reg off outside)
  · intro reg off outside
    exact hb.frame reg off (IOBinding.outside M D p b id id vals reg off outside)

#axiomsClean complete
end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
