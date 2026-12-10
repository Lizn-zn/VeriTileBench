import bench.tritonbench_g.flash_decode2_phi.FPEquiv
import bench.tritonbench_g.flash_decode2_phi.Proofs.LegacyFPEquiv
import bench.tritonbench_g.flash_decode2_phi.Proofs.SourcePair
import bench.tritonbench_g.flash_decode2_phi.Proofs.PublicIO
import bench.tritonbench_g.flash_decode2_phi.Proofs.RawInterface
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.FlashDecode2PhiBlockChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FlashDecode2
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def cand (A : Algebra Ext) (g : PhiIO.Geometry) (pid : Nat) : Invocation Ext :=
  { PhiIO.launch A g pid with kernel := Candidates.Phi._fwd_kernel_flash_decode_stage2_shared_baseKernel g.H g.S g.D g.Q g.BD }
private def prog (g : PhiIO.Geometry) (pid : Nat) : LaunchProgram := programOf (PhiIO.launch Exact.back g pid)
private theorem serialized (g : PhiIO.Geometry) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs g)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (g.B*g.H)) ∧ order=ids.map (fun i => (k,prog g i)) := by
  exact serialization_mapped k (List.range (g.B*g.H)) (prog g) (fun p => p.pids 0 * g.H + p.pids 1)
    (fun i => by simp [prog,programOf,PhiIO.launch]; exact Nat.div_add_mod i g.H |> (fun h => by simpa [Nat.mul_comm] using h)) order
    (by simpa [KernelLaunch.ofJobs,jobs,PhiIO.schedule,prog,List.map_map] using h)
private theorem schedule_pair (A : Algebra Ext) (g : PhiIO.Geometry) (ids : List Nat) (s : State Ext) :
    runSchedule (PhiIO.schedule A g ids) s = runSchedule (ids.map (cand A g)) s ∧
    ∀ bounds, ScheduleSafe bounds (PhiIO.schedule A g ids) s ↔ ScheduleSafe bounds (ids.map (cand A g)) s := by
  exact schedule_congruence (PhiIO.launch A g) (cand A g)
    (fun i st => SourcePair.source_exec A g.H g.S g.D g.Q g.BD _)
    (fun i st bounds => SourcePair.source_safe A g.H g.S g.D g.Q g.BD _ bounds) ids s

specification equivalence (g : PhiIO.Geometry) (R : Rules) : original g ≡[R] candidate g := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original g) (candidate g) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized g (Phi._fwd_kernel_flash_decode_stage2Kernel g.H g.S g.D g.Q g.BD) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized g (Candidates.Phi._fwd_kernel_flash_decode_stage2_shared_baseKernel g.H g.S g.D g.Q g.BD) (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=PhiIO.schedule A g l := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PhiIO.launch,PhiIO.schedule]
  have rs : runsOn (ys vals) A=r.map (cand A g) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PhiIO.launch,cand]
  have il : (PhiIO.decodeIO A g l id id).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (PhiIO.decodeIO A g r id id).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have sl := PhiIO.safe A g l lp id id vals dom.1.2 bounds bounded initial il
  have sr := PhiIO.safe A g r rp id id vals dom.1.2 bounds bounded initial ir
  obtain ⟨a,ha,va,fa⟩ := Raw.complete A g.B g.H g.S g.D g.Q g.BD l lp initial
  obtain ⟨b,hb,vb,fb⟩ := Raw.complete A g.B g.H g.S g.D g.Q g.BD r rp initial
  have pair := schedule_pair A g r initial
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact (pair.2 bounds).mp sr
  · change runSchedule (runsOn (xs vals) A) initial=some a
    rw [ls,PhiIO.schedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b
    rw [rs,←pair.1,PhiIO.schedule_run]; exact hb
  · intro o j _
    change Fin 1 at o; fin_cases o
    change mapCell id (a.mem "O" (j.1.val*g.D+j.2.1.val))=mapCell id (b.mem "O" (j.1.val*g.D+j.2.1.val))
    let k : TileIndex [g.BD] := (⟨j.2.1.val,lt_of_lt_of_le j.2.1.isLt dom.1.1⟩,())
    rw [va j.1.val k j.1.isLt j.2.1.isLt,vb j.1.val k j.1.isLt j.2.1.isLt]
  · intro reg off outside; exact fa reg off (PhiIO.outside A g l id id vals reg off outside)
  · intro reg off outside; exact fb reg off (PhiIO.outside A g r id id vals reg off outside)

private def witnessGeometry : PhiIO.Geometry := ⟨1,1,1,1,1,1,1⟩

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
  · refine ⟨by decide,?_⟩
    intro row hr; have h : row=0 := by change row<1 at hr; omega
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
end VeriTile.Bench.Repairs.FlashDecode2PhiBlockChecked.RoundedFP
