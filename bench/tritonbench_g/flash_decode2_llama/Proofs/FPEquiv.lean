import bench.tritonbench_g.flash_decode2_llama.FPEquiv
import bench.tritonbench_g.flash_decode2_llama.Proofs.LegacyFPEquiv
import bench.tritonbench_g.flash_decode2_llama.Proofs.SourcePair
import bench.tritonbench_g.flash_decode2_llama.Proofs.PublicIO

import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.FlashDecode2Llama.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FlashDecode2
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def cand (A : Algebra Ext) (g : KernelInterface.Geometry) (pid : Nat) : Invocation Ext :=
  { IO.launch A g pid with kernel := Candidates.Llama._fwd_kernel_flash_decode_stage2_shared_baseKernel g.H g.S g.D g.Q g.D }
private def prog (g : KernelInterface.Geometry) (pid : Nat) : LaunchProgram := programOf (IO.launch Exact.back g pid)
private theorem serialized (g : KernelInterface.Geometry) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs g)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (g.B*g.H)) ∧ order=ids.map (fun i => (k,prog g i)) := by
  exact serialization_mapped k (List.range (g.B*g.H)) (prog g) (fun p => p.pids 0 * g.H + p.pids 1)
    (fun i => by simp [prog,programOf,IO.launch]; exact Nat.div_add_mod i g.H |> (fun h => by simpa [Nat.mul_comm] using h)) order
    (by simpa [KernelLaunch.ofJobs,jobs,IO.schedule,prog,List.map_map] using h)
private theorem schedule_pair (A : Algebra Ext) (g : KernelInterface.Geometry) (ids : List Nat) (s : State Ext) :
    runSchedule (IO.schedule A g ids) s = runSchedule (ids.map (cand A g)) s ∧
    ∀ bounds, ScheduleSafe bounds (IO.schedule A g ids) s ↔ ScheduleSafe bounds (ids.map (cand A g)) s := by
  exact schedule_congruence (IO.launch A g) (cand A g)
    (fun i st => SourcePair.source_exec A g.H g.S g.D g.Q g.D _)
    (fun i st bounds => SourcePair.source_safe A g.H g.S g.D g.Q g.D _ bounds) ids s

specification equivalence (g : KernelInterface.Geometry) (R : Rules) : original g ≡[R] candidate g := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original g) (candidate g) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized g (Llama._fwd_kernel_flash_decode_stage2Kernel g.H g.S g.D g.Q g.D) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized g (Candidates.Llama._fwd_kernel_flash_decode_stage2_shared_baseKernel g.H g.S g.D g.Q g.D) (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=IO.schedule A g l := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,IO.launch,IO.schedule]
  have rs : runsOn (ys vals) A=r.map (cand A g) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,IO.launch,cand]
  have il : (IO.decodeIO A g l id id).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (IO.decodeIO A g r id id).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have sl := PublicIO.safe A g l lp id id vals dom.1 bounds bounded initial il
  have sr := PublicIO.safe A g r rp id id vals dom.1 bounds bounded initial ir
  obtain ⟨a,ha,va,fa⟩ := KernelInterface.typed A g l lp initial
  obtain ⟨b,hb,vb,fb⟩ := KernelInterface.typed A g r rp initial
  have pair := schedule_pair A g r initial
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact (pair.2 bounds).mp sr
  · change runSchedule (runsOn (xs vals) A) initial=some a
    rw [ls,PublicIO.schedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b
    rw [rs,←pair.1,PublicIO.schedule_run]; exact hb
  · intro o j _
    change Fin 1 at o; fin_cases o
    change mapCell id (a.mem "O" (j.1.val*g.D+j.2.1.val))=mapCell id (b.mem "O" (j.1.val*g.D+j.2.1.val))
    rw [va j.1.val (j.2.1,()) j.1.isLt,vb j.1.val (j.2.1,()) j.1.isLt]
  · intro reg off outside; exact fa reg off (PublicIO.outside A g l id id vals reg off outside)
  · intro reg off outside; exact fb reg off (PublicIO.outside A g r id id vals reg off outside)

private def witnessGeometry : KernelInterface.Geometry := ⟨1,1,1,1,1,by decide⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessGeometry).Inputs,
      IO.FP.admissible witnessGeometry vals ∧ StandardInputs (IO.FP.io witnessGeometry) vals ∧
      ∃ bounds s, (IO.FP.io witnessGeometry).InBounds bounds vals ∧ (IO.FP.io witnessGeometry).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessGeometry).Inputs := fun i => Fin.cases (fun _ => Ext.fin 0)
    (Fin.cases (fun _ => Ext.fin 0) (Fin.cases (fun _ => (1 : Int)) (fun i => i.elim0))) i
  let s : State Ext :=
    { mem := fun r _ => if r="L" then Cell.mk .int 1 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessGeometry).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro row hr; have h : row=0 := by change row<1 at hr; omega
    subst row; decide
  · intro i j _; change Fin 3 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j
        have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.FlashDecode2Llama.RoundedFP
