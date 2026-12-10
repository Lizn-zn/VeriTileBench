import bench.tritonbench_g.kldiv_compute.FPEquiv
import bench.tritonbench_g.kldiv_compute.Proofs.LegacyFPEquiv
import bench.tritonbench_g.kldiv_compute.Proofs.PublicIO
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.KldivCompute.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.VectorAddition
open ValueProofs (gridCount)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
private theorem candidate_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters)
    (s : State α) (bounds : RegionName → Nat)
    (hx : p.n ≤ bounds p.x) (hy : p.n ≤ bounds p.y) (ho : p.n ≤ bounds p.output) :
    TraceSafe M bounds (KernelDSL.commutedKernel p) s := by
  simp (maxSteps := 900000) [TraceSafe, Safety.traceSafeList_unfold,
    Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
    Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
    Safety.addressSafe_unfold, Safety.maskActive_unfold, Safety.safeAlg_unfold,
    source,KernelDSL.kernel,KernelDSL.commutedKernel,KernelDSL.family,KernelDSL.kldivergence_kernel,KernelDSL.kldivergence_kernel_index_commutedKernel, VeriTile.Bench.TritonBenchG.KldivCompute.TypedSource.kernel,
    VeriTile.Bench.TritonBenchG.KldivCompute.TypedSource.kernel_fp32_fp32,VeriTile.Bench.Repairs.KldivCompute.SelectedSource.original,VeriTile.Bench.Repairs.KldivCompute.SelectedSource.commuted,
    ComputeKernel.surfaceBody, run, step, FP.Structural.evalExpr, evalComputeOp,
    evalOp_unfold, Option.bind, Algebra.withDefaultPrecision, resolvePrecision,
    ComputeDType.eraseDType, State.setReg, numeric, numericLt, natLt, bop, store, Region.cast]
  exact ⟨fun _ active => lt_of_lt_of_le active hx,
    fun _ active => lt_of_lt_of_le active hy, fun _ active => lt_of_lt_of_le active ho⟩

private def prog (p : Parameters) (pid : Nat) : LaunchProgram := programOf (PublicIO.invocation Exact.back p pid)
private def cjob (A : Algebra Ext) (p : Parameters) (pid : Nat) : Invocation Ext :=
  { PublicIO.invocation A p pid with kernel := KernelDSL.commutedKernel p }
private theorem serialized (p : Parameters) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs p)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (gridCount p)) ∧ order = ids.map (fun i => (k,prog p i)) := by
  exact serialization_mapped k (List.range (gridCount p)) (prog p)
    (fun g => g.pids 0) (fun i => by simp [prog,programOf,PublicIO.invocation]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)
private theorem whole (A : Algebra Ext) (p : Parameters) (ids : List Nat)
    (positive : 0<p.block) (perm : ids.Perm (List.range (gridCount p))) (s : State Ext) :
    ∃ final, runSchedule (ids.map (PublicIO.invocation A p)) s = some final ∧
      final.mem = PointwisePrograms.finalMemory (Program.resultCell A p) p s.mem := by
  rw [PublicIO.schedules_eq]
  apply PointwisePrograms.complete_schedule (Program.resultCell A p) ?_ p _ ?_ s positive ids perm
  · intro a b o h; simp only [Program.resultCell,h]
  · intro pid current
    let initial := (PublicIO.invocation A p pid).initial current
    obtain ⟨final,executed,memory⟩ := Program.complete_correct A p initial
    refine ⟨final,executed,memory.trans ?_⟩
    funext r o
    simpa only [initial,PublicIO.invocation,Invocation.initial,bindRegisters,List.foldl_nil,
      Option.getD_some,↓reduceIte,PointwisePrograms.oneMemory] using Program.expected_cell A p initial r o
private theorem candidate_run (A : Algebra Ext) (p : Parameters) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (cjob A p)) s = runSchedule (ids.map (PublicIO.invocation A p)) s := by
  induction ids generalizing s with
  | nil => rfl
  | cons i rest ih =>
    have he : (cjob A p i).run s = (PublicIO.invocation A p i).run s :=
      (EquivalenceProof.execution_eq A p _).symm
    simp only [List.map_cons,runSchedule,he]
    cases (PublicIO.invocation A p i).run s <;> simp [ih]
private theorem safeCandidate (A : Algebra Ext) (p : Parameters) (bounds : RegionName → Nat)
    (hx : p.n≤bounds p.x) (hy : p.n≤bounds p.y) (ho : p.n≤bounds p.output)
    (ids : List Nat) (s : State Ext) : ScheduleSafe bounds (ids.map (cjob A p)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons i rest ih =>
    refine ⟨?_,fun t _ => ih t⟩
    exact candidate_safe A p ((cjob A p i).initial s) bounds hx hy ho

specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original p) (candidate p) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized p (KernelDSL.kernel p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized p (KernelDSL.commutedKernel p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) A = l.map (PublicIO.invocation A p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation]
  have rs : runsOn (ys vals) A = r.map (cjob A p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation,cjob]
  by_cases zero : p.block=0
  · have hgrid : gridCount p=0 := by simp [gridCount,zero]
    rw [hgrid] at lp rp
    have el : l=[] := List.perm_nil.mp lp
    have er : r=[] := List.perm_nil.mp rp
    have xl : runsOn (xs vals) A=[] := by simp [ls,el]
    have yr : runsOn (ys vals) A=[] := by simp [rs,er]
    refine ⟨?_,?_,initial,initial,?_,?_,fun _ _ _ => rfl,fun _ _ _ => rfl,fun _ _ _ => rfl⟩
    · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [xl]; trivial
    · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [yr]; trivial
    · change runSchedule (runsOn (xs vals) A) initial=some initial; rw [xl]; rfl
    · change runSchedule (runsOn (ys vals) A) initial=some initial; rw [yr]; rfl
  · have pos : 0<p.block := Nat.pos_of_ne_zero zero
    have capacity {n b : Nat} (h : ∀ i : Fin n, i.val<b) : n≤b := by
      by_contra hn; exact Nat.lt_irrefl b (h ⟨b,by omega⟩)
    change (PublicIO.io A p).InBounds bounds vals at bounded
    have hx : p.n≤bounds p.x := capacity (fun j => bounded.2.1 0 (j,()) trivial)
    have hy : p.n≤bounds p.y := capacity (fun j => bounded.2.1 1 (j,()) trivial)
    have ho : p.n≤bounds p.output := capacity (fun j => bounded.2.2.1 0 (j,()) trivial)
    obtain ⟨a,ha,ma⟩ := whole A p l pos lp initial
    obtain ⟨b,hb,mb⟩ := whole A p r pos rp initial
    have frame (q : State Ext) (hm : q.mem = PointwisePrograms.finalMemory (Program.resultCell A p) p initial.mem) :
        (IO.FP.io p).Frame vals initial q := by
      intro reg off outside
      rw [hm]
      unfold PointwisePrograms.finalMemory
      rw [if_neg]
      rintro ⟨same,active⟩
      have h := outside.1 ⟨0,by simp [IO.FP.io,windows,PublicIO.io]⟩ (⟨off,active⟩,()) trivial
      exact h.elim (fun h => h same) (fun h => h rfl)
    refine ⟨?_,?_,a,b,?_,?_,?_,frame a ma,frame b mb⟩
    · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact PublicIO.safe A p bounds hx hy ho l initial
    · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact safeCandidate A p bounds hx hy ho r initial
    · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls]; exact ha
    · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs,candidate_run]; exact hb
    · intro o j _; change mapCell id (a.mem _ _) = mapCell id (b.mem _ _); rw [ma,mb]

theorem legal_inputs (p : Parameters) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io p).Inputs,
      IO.FP.admissible p vals ∧ StandardInputs (IO.FP.io p) vals ∧
      ∃ bounds s, (IO.FP.io p).InBounds bounds vals ∧ (IO.FP.io p).InputCells vals s := by
  classical
  let vals : (IO.FP.io p).Inputs := fun i _ => defaultValue (IO.FP.io p).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io p).buffers then p.n else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i <;> simpa [bounds,IO.FP.io,windows,PublicIO.io,PublicIO.read] using (show TileIndex [p.n] from j).1.isLt
    · intro i j _; change Fin 1 at i; fin_cases i; simpa [bounds,IO.FP.io,windows,PublicIO.io,PublicIO.write] using (show TileIndex [p.n] from j).1.isLt
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.KldivCompute.RoundedFP
