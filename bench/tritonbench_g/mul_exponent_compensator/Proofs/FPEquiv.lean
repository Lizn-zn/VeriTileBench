import bench.tritonbench_g.mul_exponent_compensator.FPEquiv
import bench.tritonbench_g.mul_exponent_compensator.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.MulExponentCompensator.Contiguous.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private theorem mul_swap (a b : Ext) : a.mul b=b.mul a := by
  cases a <;> cases b <;> simp [Ext.mul,mul_comm,Ext.isZero,Ext.positive,BEq.comm]
private theorem flip_rounded (r : Rounding) (plans : Plans) : Commuted.flipMul (RoundedKernelPair.backend r plans)=RoundedKernelPair.backend r plans := by
  let M := RoundedKernelPair.backend r plans
  change Commuted.flipMul M=M
  unfold Commuted.flipMul
  have eq : (fun p d op a b => match op with | .mul => M.binary p d .mul b a | _ => M.binary p d op a b) = M.binary := by
    funext p d op a b
    cases op <;> try rfl
    change r.apply none p d (b.mul a)=r.apply none p d (a.mul b)
    rw [mul_swap b a]
  calc
    _ = {M with binary := M.binary} := congrArg (fun f => {M with binary := f}) eq
    _ = M := by cases M; rfl
private def prog (src dst : RegionName) (n B pid : Nat) : LaunchProgram := programOf (Interface.invocation Exact.back src dst n B pid)
private theorem serialized (src dst : RegionName) (n B : Nat) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs src dst n B)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (grid n B)) ∧ order=ids.map (fun i => (k,prog src dst n B i)) := by
  exact serialization_mapped k (List.range (grid n B)) (prog src dst n B) (fun g => g.pids 0)
    (fun i => by simp [prog,programOf,Interface.invocation]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)

specification equivalence (src dst : RegionName) (n B : Nat) (R : Rules) : original src dst n B ≡[R] candidate src dst n B := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original src dst n B) (candidate src dst n B) rfl
    (fun M => Commuted.flipMul M=M) flip_rounded
  intro A flip allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized src dst n B (candidateKernel src dst n B) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized src dst n B (scalarLeftKernel src dst n B) (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=l.map (Interface.invocation A src dst n B) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Interface.invocation]
  have rs : runsOn (ys vals) A=r.map (Commuted.invocation A src dst n B) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Interface.invocation,Commuted.invocation]
  have hx : ∀ i, i<n → i<bounds src := fun i hi => bounded.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have hy : ∀ i, i<n → i<bounds dst := fun i hi => bounded.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  obtain ⟨a,ha,ma⟩ := ScheduledSource.complete A src dst n B dom.1 l lp initial
  obtain ⟨b,hb,mb⟩ := ScheduledSource.complete A src dst n B dom.1 r rp initial
  have frame (q : State Ext) (hm : q.mem=gridExpectedMemory A (parameters src dst n B) initial) :
      (IO.FP.io src dst n B).Frame vals initial q := by
    intro reg off outside
    rw [hm]
    have untouched : ¬(reg=dst ∧ off<n) := by
      rintro ⟨rfl,hi⟩
      have h := outside.1 (0 : Fin 1) (⟨off,hi⟩,()) trivial
      exact h.elim (fun h=>h rfl) (fun h=>h rfl)
    exact if_neg untouched
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a ma,frame b mb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact SourceSafety.schedule_safe A src dst n B bounds hx hy l initial
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact Commuted.schedule_safe A src dst n B bounds hx hy r initial
  · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs,Commuted.run_schedule,flip]; exact hb
  · intro o j _; change mapCell id (a.mem _ _) = mapCell id (b.mem _ _); rw [ma,mb]

theorem legal_inputs (src dst : RegionName) (n B : Nat) (pos : 0<B) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io src dst n B).Inputs,
      IO.FP.admissible src dst n B vals ∧ StandardInputs (IO.FP.io src dst n B) vals ∧
      ∃ bounds s, (IO.FP.io src dst n B).InBounds bounds vals ∧ (IO.FP.io src dst n B).InputCells vals s := by
  classical
  let vals : (IO.FP.io src dst n B).Inputs := fun i _ => defaultValue (IO.FP.io src dst n B).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io src dst n B).buffers then n else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,pos,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 1 at i; fin_cases i; simpa [bounds,IO.FP.io,windows,Interface.io] using (show TileIndex [n] from j).1.isLt
    · intro i j _; change Fin 1 at i; fin_cases i; simpa [bounds,IO.FP.io,windows,Interface.io] using (show TileIndex [n] from j).1.isLt
    · intro i; exact i.elim0
  · intro i j _; change Fin 1 at i; fin_cases i; rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MulExponentCompensator.Contiguous.RoundedFP
