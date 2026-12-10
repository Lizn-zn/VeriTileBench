import bench.tritonbench_g.rms_norm_triton.FPEquiv
import bench.tritonbench_g.rms_norm_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.RmsNormTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.RmsNormTriton Whole
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private def actualRun [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α)
    (pid : Nat) (s : State α) :
    { t : State α // run mdl (ActualRow.source c).surfaceBody (ActualRow.entry epsilon pid s) = some t } := by
  refine ⟨?_, ?_⟩
  swap
  simp (maxSteps := 500000) [ActualRow.source, runtimeKernel, VeriTile.Bench.TritonBenchG.RmsNormTriton.rms_norm_kernel, ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, store, Option.bind,
    ComputeDType.eraseDType,
    numeric, bop, natLt, rowState, ActualRow.entry, ofFloat, toFloat,
    TileShape.axisDim, Region.cast, State.setReg]
  try rfl

private theorem actual_readback [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α)
    (pid : Nat) (s : State α) (i : Fin c.B) (hi : i.val < c.N) :
    (actualRun mdl c epsilon pid s).val.mem c.Y (pid*c.N+i.val) =
      Cell.mk .real (ActualRow.rowValue mdl c epsilon
        (fun j => (s.mem c.X (pid*c.N+j)).read .real)
        (fun j => (s.mem c.W j).read .real) i.val) := by
  simp only [actualRun, store]
  have injective : Function.Injective (fun j : TileIndex [c.B] => pid*c.N+j.1.val) := by
    intro a b h
    dsimp only at h
    apply Prod.ext
    · apply Fin.ext; omega
    · exact Subsingleton.elim _ _
  erw [State.masked_scatter_readback (r := c.Y)
    (active := fun j : TileIndex [c.B] => j.1.val < c.N)
    (i := (i,PUnit.unit)) (hi := hi) (hinj := injective)]
  simp only [ActualRow.rowValue,ActualRow.inputTile,ActualRow.weightTile,hi,if_true,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,State.setReg,rowState,ActualRow.entry,
    Nat.zero_add,Nat.mul_one,Int.zero_sub,←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast,Int.toNat_neg_natCast,Nat.sub_zero]
  rfl


private theorem actual_frame [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α)
    (pid : Nat) (s : State α) (region : RegionName) (a : Nat)
    (outside : ActualRow.Outside c pid region a) :
    (actualRun mdl c epsilon pid s).val.mem region a = s.mem region a := by
  simp only [actualRun,store]
  rw [State.masked_scatter_frame]
  rcases outside with hr | ho
  · exact Or.inl hr
  · exact Or.inr (fun i _ hi => ho i.1 hi)

private def rowExec [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α)
    (pid : Nat) (s : State α) : Option (State α) :=
  run mdl (ActualRow.source c).surfaceBody (ActualRow.entry epsilon pid s)

private def runRows [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α) :
    List Nat → State α → Option (State α)
  | [], s => some s
  | pid::rest, s => (rowExec mdl c epsilon pid s).bind (runRows mdl c epsilon rest)



private theorem rows_result [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α)
    (xSeparate : c.X ≠ c.Y) (wSeparate : c.W ≠ c.Y) (rows : List Nat) (s : State α) :
    ∃ final, runRows mdl c epsilon rows s = some final ∧
      (∀ row ∈ rows, ∀ i : Fin c.N, final.mem c.Y (row*c.N+i.val) =
        Cell.mk .real (ActualRow.rowValue mdl c epsilon
          (fun j => (s.mem c.X (row*c.N+j)).read .real)
          (fun j => (s.mem c.W j).read .real) i.val)) ∧
      (∀ region a, (∀ row ∈ rows, ActualRow.Outside c row region a) → final.mem region a = s.mem region a) := by
  induction rows generalizing s with
  | nil =>
    refine ⟨s,rfl,?_,?_⟩
    · intro row h; simp at h
    · intro region a _; rfl
  | cons pid rest ih =>
    let middle := (actualRun mdl c epsilon pid s).val
    have ran : rowExec mdl c epsilon pid s = some middle := (actualRun mdl c epsilon pid s).property
    obtain ⟨final,tail,values,frame⟩ := ih middle
    have xf (a : Nat) : middle.mem c.X a = s.mem c.X a :=
      actual_frame mdl c epsilon pid s c.X a (Or.inl xSeparate)
    have wf (a : Nat) : middle.mem c.W a = s.mem c.W a :=
      actual_frame mdl c epsilon pid s c.W a (Or.inl wSeparate)
    refine ⟨final,?_,?_,?_⟩
    · simp only [runRows,ran,Option.bind_some,tail]
    · intro row covered i
      by_cases hr : row ∈ rest
      · rw [values row hr i]
        simp only [xf,wf]
      · have roweq : row = pid := (List.mem_cons.mp covered).resolve_right hr
        subst row
        rw [frame c.Y (pid*c.N+i.val) (fun q hq => Or.inr (fun j hj equal =>
          hr ((VeriTile.Bench.Lemmas.IndexBounds.row_major_injective i.isLt hj equal).1 ▸ hq)))]
        exact actual_readback mdl c epsilon pid s ⟨i.val,Nat.lt_of_lt_of_le i.isLt c.complete⟩ i.isLt
    · intro region a outside
      rw [frame region a (fun q hq => outside q (List.mem_cons_of_mem pid hq))]
      exact actual_frame mdl c epsilon pid s region a (outside pid List.mem_cons_self)

/-- Original one-program-per-row launch in any complete order; no autotuning
exists in this source. Includes M=0 and empty normalized axes. -/
private theorem grid_result [Inhabited α] (mdl : Algebra α) (c : Layout) (epsilon : α)
    (xSeparate : c.X ≠ c.Y) (wSeparate : c.W ≠ c.Y)
    (rows : List Nat) (schedule : rows.Perm (List.range c.M)) (s : State α) :
    ∃ final, runRows mdl c epsilon rows s = some final ∧
      (∀ row : Fin c.M, ∀ i : Fin c.N, final.mem c.Y (row.val*c.N+i.val) =
        Cell.mk .real (ActualRow.rowValue mdl c epsilon
          (fun j => (s.mem c.X (row.val*c.N+j)).read .real)
          (fun j => (s.mem c.W j).read .real) i.val)) ∧
      (∀ region a, (region ≠ c.Y ∨ c.M*c.N ≤ a) → final.mem region a = s.mem region a) := by
  obtain ⟨final,ran,values,frame⟩ := rows_result mdl c epsilon xSeparate wSeparate rows s
  refine ⟨final,ran,?_,?_⟩
  · intro row i
    exact values row.val (schedule.mem_iff.mpr (List.mem_range.mpr row.isLt)) i
  · intro region a outside
    apply frame
    intro row hr
    rcases outside with h | h
    · exact Or.inl h
    · right
      intro i hi equal
      have rowBound : row < c.M := List.mem_range.mp (schedule.mem_iff.mp hr)
      have small : row*c.N+i.val < c.M*c.N := by
        calc
          row*c.N+i.val < row*c.N+c.N := Nat.add_lt_add_left hi _
          _ = (row+1)*c.N := by ring
          _ ≤ c.M*c.N := Nat.mul_le_mul_right c.N rowBound
      omega
private theorem run_eq {α : Type} [Inhabited α] (M : Algebra α)
    (c : Layout) (eps : ℝ) (s : State α) :
    FP.Structural.exec M ((runtimeCandidate c.Y c.X c.W c.N c.B)) s =
      FP.Structural.exec M (ActualRow.source c) s := by
  change run M
      (((runtimeCandidate c.Y c.X c.W c.N c.B)).surfaceBody.take 3 ++ (ActualRow.source c).surfaceBody.drop 3) s =
    run M
      ((ActualRow.source c).surfaceBody.take 3 ++ (ActualRow.source c).surfaceBody.drop 3) s
  rw [run_append, run_append]
  congr 1
  simp [runtimeCandidate,rms_norm_kernel_index_commutedKernel,ActualRow.source,runtimeKernel,rms_norm_kernel,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,bop,store,Option.bind,numeric,
    Region.cast,State.setReg,Nat.mul_comm]
  funext d sh n
  split_ifs <;> subst_vars <;> simp [FP.Structural.bop, Nat.mul_comm]
  all_goals
    funext i
    change ((⟨_⟩ : RegionName), 0+c.N*s.pids 0) = ((⟨_⟩ : RegionName), 0+s.pids 0*c.N)
    rw [Nat.mul_comm c.N (s.pids 0)]


private theorem row_safe {α : Type} [Inhabited α] (M : Algebra α) (c : Layout) (eps : ℝ)
    (pid : Nat) (s : State α) (bounds : RegionName → Nat)
    (input : ∀ i : Fin c.B,i.val<c.N → pid*c.N+i.val<bounds c.X)
    (weight : ∀ i : Fin c.B,i.val<c.N → i.val<bounds c.W)
    (output : ∀ i : Fin c.B,i.val<c.N → pid*c.N+i.val<bounds c.Y)
    (epsilon : α) :
    TraceSafe M bounds (ActualRow.source c) (ActualRow.entry epsilon pid s) := by
  simp [TraceSafe,ActualRow.source,runtimeKernel,rms_norm_kernel,ActualRow.entry,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,
    numeric,bop,natLt,rowState,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg]
  exact ⟨input,weight,output⟩

private theorem candidate_safe {α : Type} [Inhabited α] (M : Algebra α) (c : Layout) (eps : ℝ)
    (pid : Nat) (s : State α) (bounds : RegionName → Nat)
    (input : ∀ i : Fin c.B,i.val<c.N → pid*c.N+i.val<bounds c.X)
    (weight : ∀ i : Fin c.B,i.val<c.N → i.val<bounds c.W)
    (output : ∀ i : Fin c.B,i.val<c.N → pid*c.N+i.val<bounds c.Y)
    (epsilon : α) :
    TraceSafe M bounds ((runtimeCandidate c.Y c.X c.W c.N c.B)) (ActualRow.entry epsilon pid s) := by
  simp [TraceSafe,runtimeCandidate,rms_norm_kernel_index_commutedKernel,ActualRow.entry,ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,
    numeric,bop,natLt,rowState,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg]
  simpa only [Nat.mul_comm c.N pid] using And.intro input (And.intro weight output)


private def job (A : Algebra Ext) (c : Layout) (eps : Ext) (pid : Nat) : Invocation Ext :=
  { KernelSafety.invocation A c 0 pid eps with backend := A }
private def cand (A : Algebra Ext) (c : Layout) (eps : Ext) (pid : Nat) : Invocation Ext :=
  { job A c eps pid with kernel := runtimeCandidate c.Y c.X c.W c.N c.B }
private def prog (c : Layout) (eps : Ext) (pid : Nat) : LaunchProgram :=
  programOf (KernelSafety.invocation Exact.back c 0 pid eps) [⟨"eps",.real,[],fun _ => eps⟩]
private theorem serialized (c : Layout) (eps : Ext) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs c eps)] order) :
    ∃ ids : List Nat, ids.Perm (List.range c.M) ∧ order=ids.map (fun i => (k,prog c eps i)) := by
  exact serialization_mapped k (List.range c.M) (prog c eps) (fun g => g.pids 0)
    (fun i => by simp [prog,programOf,KernelSafety.invocation]) order
    (by simpa [KernelLaunch.ofInvocations,jobs,prog,List.map_map,KernelSafety.invocation] using h)
private theorem source_schedule (A : Algebra Ext) (c : Layout) (eps : Ext) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (job A c eps)) s=runRows A c eps ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons i rest ih =>
    change (rowExec A c eps i s).bind _=(rowExec A c eps i s).bind _
    congr 1; funext t; exact ih t
private theorem candidate_schedule (A : Algebra Ext) (c : Layout) (eps : Ext) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (cand A c eps)) s=runSchedule (ids.map (job A c eps)) s := by
  induction ids generalizing s with
  | nil => rfl
  | cons i rest ih =>
    have same : (cand A c eps i).run s=(job A c eps i).run s := run_eq A c 0 _
    simp only [List.map_cons,runSchedule,same]
    congr 1; funext t; exact ih t
private theorem safeRows (A : Algebra Ext) (c : Layout) (eps : Ext) (v : Bool) (ids : List Nat)
    (members : ∀ pid∈ids,pid<c.M) (vals : (IO.FP.io c).Inputs) (bounds : RegionName → Nat)
    (hb : (IO.FP.io c).InBounds bounds vals) (s : State Ext) :
    ScheduleSafe bounds (ids.map (fun i => if v then cand A c eps i else job A c eps i)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons i rest ih =>
    have hr := members i (by simp)
    have hx (j : Fin c.B) (h : j.val<c.N) : i*c.N+j.val<bounds c.X := hb.2.1 (0 : Fin 2) (⟨i,hr⟩,⟨j.val,h⟩,()) trivial
    have hw (j : Fin c.B) (h : j.val<c.N) : j.val<bounds c.W := hb.2.1 (1 : Fin 2) (⟨j.val,h⟩,()) trivial
    have ho (j : Fin c.B) (h : j.val<c.N) : i*c.N+j.val<bounds c.Y := hb.2.2.1 (0 : Fin 1) (⟨i,hr⟩,⟨j.val,h⟩,()) trivial
    refine ⟨?_,fun t _=>ih (fun j hj =>members j (List.mem_cons_of_mem _ hj)) t⟩
    cases v
    · exact row_safe A c 0 i s bounds hx hw ho eps
    · exact candidate_safe A c 0 i s bounds hx hw ho eps

specification equivalence (c : Layout) (eps : Ext) (R : Rules) : original c eps ≡[R] candidate c eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c eps) (candidate c eps) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized c eps (ActualRow.source c) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized c eps (runtimeCandidate c.Y c.X c.W c.N c.B) (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=l.map (job A c eps) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,job,KernelSafety.invocation]
  have rs : runsOn (ys vals) A=r.map (cand A c eps) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,job,cand,KernelSafety.invocation]
  obtain ⟨a,ha,va,fa⟩ := grid_result A c eps dom.1.1 dom.1.2 l lp initial
  obtain ⟨b,hb,vb,fb⟩ := grid_result A c eps dom.1.1 dom.1.2 r rp initial
  have outside (reg : RegionName) (off : Nat) (h : (IO.FP.io c).Outside vals reg off) : reg≠c.Y ∨ c.M*c.N≤off := by
    by_cases eq : reg=c.Y
    · right
      by_contra hn
      have hlt : off<c.M*c.N := Nat.lt_of_not_ge hn
      have hp : 0<c.N := by nlinarith
      have hr : off/c.N<c.M := (Nat.div_lt_iff_lt_mul hp).mpr hlt
      have hc : off%c.N<c.N := Nat.mod_lt _ hp
      have hne := (h.1 (0 : Fin 1) (⟨off/c.N,hr⟩,⟨off%c.N,hc⟩,()) trivial).resolve_left (not_not.mpr eq)
      apply hne
      change off = off / c.N * c.N + off % c.N
      exact (by simpa [Nat.mul_comm] using (Nat.div_add_mod off c.N).symm)
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]
    exact safeRows A c eps Bool.false l (fun i h=>List.mem_range.mp (lp.subset h)) vals bounds bounded initial
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]
    exact safeRows A c eps Bool.true r (fun i h=>List.mem_range.mp (rp.subset h)) vals bounds bounded initial
  · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls,source_schedule]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs,candidate_schedule,source_schedule]; exact hb
  · intro o j _; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem c.Y (j.1.val*c.N+j.2.1.val))=mapCell id (b.mem c.Y (j.1.val*c.N+j.2.1.val))
    rw [va j.1 j.2.1,vb j.1 j.2.1]
  · intro reg off h; exact fa reg off (outside reg off h)
  · intro reg off h; exact fb reg off (outside reg off h)

private def witnessLayout : Layout := ⟨"X","W","Y",1,1,1,by decide⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessLayout).Inputs,
      IO.FP.admissible witnessLayout vals ∧ StandardInputs (IO.FP.io witnessLayout) vals ∧
      ∃ bounds s, (IO.FP.io witnessLayout).InBounds bounds vals ∧ (IO.FP.io witnessLayout).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessLayout).Inputs := fun i _ => defaultValue (IO.FP.io witnessLayout).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessLayout).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,by exact ⟨by decide,by decide⟩,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RmsNormTriton.RoundedFP
