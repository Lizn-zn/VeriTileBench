import bench.tritonbench_g.dequantize_matmul.FPEquiv
import bench.tritonbench_g.dequantize_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
import Mathlib.Tactic.FinCases

namespace VeriTile.Bench.Repairs.DequantizeMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelResult
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def prog (p : Parameters) (i : Program) : LaunchProgram :=
  programOf (PublicIO.invocation Exact.back p Bool.false i)
private theorem serialized (p : Parameters) (k : ComputeKernel) (seq : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.ofJobs k (jobs p)] seq) :
    ∃ ids : List Program, ids.Perm (KernelGrid.order p) ∧ seq=ids.map (fun i=>(k,prog p i)) := by
  apply serialization_mapped k (KernelGrid.order p) (prog p) (fun g=>(g.pids 0,g.pids 1))
    (fun i=>by cases i; rfl) seq
  change Serialization [⟨k,(jobs p).map (fun j=>programOf j)⟩] seq at h
  simpa only [jobs,List.map_map,Function.comp_def,prog] using h

private theorem complete_order (M : Algebra Ext) (p : Parameters) (hK : 0<p.BK) (hN : 0<p.BN)
    (sep : KernelGrid.Separate p) (ids : List Program) (perm : ids.Perm (KernelGrid.order p)) (s : State Ext) :
    ∃ final, KernelGrid.run M p Bool.false ids s=some final ∧
      (∀ o,o<p.K*p.N → final.mem p.output o=KernelGrid.reference M p s o) ∧
      (∀ r o,r≠p.output ∨ p.K*p.N≤o → final.mem r o=s.mem r o) := by
  refine ⟨KernelGrid.finalState M p ids s,KernelGrid.run_finalState M p ids s,?_,?_⟩
  · intro o ho
    obtain ⟨id,mem,i,active,eq⟩ := KernelGrid.covered p hK hN o ho
    have hit : KernelGrid.Hit p ids o := ⟨id,perm.mem_iff.mpr mem,i,active,eq⟩
    rw [KernelGrid.final_point M p sep s s ⟨fun _=>rfl,fun _=>rfl⟩]
    simp [hit]
  · intro r o miss
    rw [KernelGrid.final_point M p sep s s ⟨fun _=>rfl,fun _=>rfl⟩]
    rcases miss with hr|ho
    · simp [hr]
    · have no : ¬KernelGrid.Hit p ids o := by
        rintro ⟨id,mem,i,active,eq⟩
        have h := offset_bound p id i active
        omega
      simp [no]

specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original p) (candidate p) rfl
  intro M allowed xs ys hxs hys vals dom bounds inb initial cells
  obtain ⟨hK,hN,sep,bytes⟩ := dom.1
  obtain ⟨l,lp,le⟩ := serialized p (kernel Bool.false p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized p (kernel Bool.true p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (PublicIO.invocation M p Bool.false) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation]
  have rs : runsOn (ys vals) M=r.map (PublicIO.invocation M p Bool.true) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation]
  obtain ⟨a,ha,va,fa⟩ := complete_order M p hK hN sep l lp initial
  obtain ⟨b,hb,vb,fb⟩ := complete_order M p hK hN sep r rp initial
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact PublicIO.schedule_safe M p Bool.false bounds vals inb l initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact PublicIO.schedule_safe M p Bool.true bounds vals inb r initial
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact (PublicIO.schedule_eq M p Bool.false l initial).trans ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs]; exact (PublicIO.schedule_eq M p Bool.true r initial).trans ((KernelWhole.same_run M p r initial).symm.trans hb)
  · intro o j active
    have oz : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (a.mem p.output j.1.val)=mapCell id (b.mem p.output j.1.val)
    rw [va _ j.1.isLt,vb _ j.1.isLt]
  · intro r o outside
    exact fa r o (PublicIO.outside_extent M p Bool.false vals r o outside)
  · intro r o outside
    exact fb r o (PublicIO.outside_extent M p Bool.false vals r o outside)

private def witnessParameters : Parameters := ⟨"B","scale","out",1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters).Inputs,
      IO.FP.admissible witnessParameters vals ∧ StandardInputs (IO.FP.io witnessParameters) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters).InBounds bounds vals ∧
        (IO.FP.io witnessParameters).InputCells vals s := by
  let io := IO.FP.io witnessParameters
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _=>if r="B" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨by decide,by decide,⟨by decide,by decide⟩,?_⟩
    intro i; exact ⟨0,rfl⟩
  · intro i j active; change Fin 2 at i; fin_cases i
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i <;>
        (change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide)
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.DequantizeMatmul.RoundedFP
