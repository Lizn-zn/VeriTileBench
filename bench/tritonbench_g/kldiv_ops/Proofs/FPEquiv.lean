import bench.tritonbench_g.kldiv_ops.FPEquiv
import bench.tritonbench_g.kldiv_ops.Proofs.RoundedBackward
import bench.tritonbench_g.kldiv_ops.Proofs.RoundedForward

namespace VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000
private def prog (pid : Nat) : LaunchProgram := {pids := axis0 pid}
private def launch (M : Algebra Ext) (p : Parameters) (flag side : Bool) (pid : Nat) : Invocation Ext :=
  (prog pid).on (if side then KernelDSL.backwardCandidate p flag else KernelDSL.backward p flag) M
private theorem serialized (p : Parameters) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.grid k p.rows] order) :
    ∃ ids : List Nat, ids.Perm (List.range p.rows) ∧ order=ids.map (fun i=>(k,prog i)) :=
  serialization_mapped k (List.range p.rows) prog (fun g=>g.pids 0) (fun i=>rfl) order h

private theorem schedule_run (M : Algebra Ext) (p : Parameters) (flag : Bool)
    (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (launch M p flag Bool.false)) s=
      VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms.runSchedule
        (fun row current => run M (backward p flag).surfaceBody (Program.atRow current row)) ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons row rest ih =>
    simp only [List.map_cons,runSchedule,VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms.runSchedule]
    change (run M (KernelDSL.backward p flag).surfaceBody (Program.atRow s row)).bind _=_
    rw [KernelDSL.backward_eq]
    congr 1
    funext t
    exact ih t

private theorem source_safe (M : Algebra Ext) (p : Parameters) (flag : Bool) (positive : 0<p.block)
    (ids : List Nat) (members : ∀ row∈ids,row<p.rows)
    (bounds : RegionName → Nat) (ht : ∀ i,i<p.rows*p.cols → i<bounds p.T)
    (ho : ∀ i,i<p.rows*p.cols → i<bounds p.O) (s : State Ext) :
    ScheduleSafe bounds (ids.map (launch M p flag Bool.false)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons row rest ih =>
    refine ⟨?_,fun t _=>ih (fun x hx=>members x (by simp [hx])) t⟩
    change TraceSafe M bounds (KernelDSL.backward p flag) (Program.atRow s row)
    apply ActualSafetyBackward.source_safe M p flag _ positive bounds
    · intro col active; exact ht _ (KernelResults.offset_lt p row col (members row (by simp)) active)
    · intro col active; exact ho _ (KernelResults.offset_lt p row col (members row (by simp)) active)

specification equivalenceBackward (p : Parameters) (flag : Bool) (red : Nat) (R : Rules) :
    originalBackward p flag red ≡[R] candidateBackward p flag red := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (originalBackward p flag red) (candidateBackward p flag red) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized p (KernelDSL.backward p flag) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized p (KernelDSL.backwardCandidate p flag) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (launch M p flag Bool.false) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,launch]
  have rs : runsOn (ys vals) M=r.map (launch M p flag Bool.true) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,launch]
  have ht : ∀ i,i<p.rows*p.cols → i<bounds p.T := fun i hi=>bounded.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have ho : ∀ i,i<p.rows*p.cols → i<bounds p.O := fun i hi=>bounded.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have con := schedule_congruence (launch M p flag Bool.false) (launch M p flag Bool.true)
      (fun pid st=> (ActualSourcePair.backward_run M p flag (Program.atRow st pid)).symm)
      (fun pid st bounds=>(ActualSourcePair.backward_safe M p flag bounds (Program.atRow st pid)).symm) r initial
  obtain ⟨a,ha,ma⟩ := ActualBackward.schedule_complete M p flag l initial dom.1.1
  obtain ⟨b,hb,mb⟩ := ActualBackward.schedule_complete M p flag r initial dom.1.1
  have frame (t : State Ext) (ids : List Nat) (perm : ids.Perm (List.range p.rows))
      (hm : t.mem=ActualBackward.gridModel M p flag ids initial.mem) :
      (IO.FP.io p red .backward).Frame vals initial t := by
    intro region i outside
    rw [hm]
    apply ActualBackward.grid_frame
    intro row hrow
    by_cases eq : region=p.O
    · right; right
      have tail : p.rows*p.cols ≤ i := by
        by_contra! lt
        exact (outside.1 (0 : Fin 1) (⟨i,lt⟩,()) trivial).elim (fun h=>h eq) (fun h=>h rfl)
      have hr := List.mem_range.mp (perm.mem_iff.mp hrow)
      exact le_trans (by simpa [Nat.add_mul] using Nat.mul_le_mul_right p.cols (show row+1 ≤ p.rows by omega)) tail
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l lp ma,frame b r rp mb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]
    exact source_safe M p flag dom.1.1 l (fun i h=>List.mem_range.mp (lp.mem_iff.mp h)) bounds ht ho initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact (con.2 bounds).mp (source_safe M p flag dom.1.1 r (fun i h=>List.mem_range.mp (rp.mem_iff.mp h)) bounds ht ho initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,schedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,←con.1,schedule_run]; exact hb
  · intro o j active; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem p.O j.1.val)=mapCell id (b.mem p.O j.1.val)
    obtain ⟨_,hr,hc,idx⟩ := KernelResults.coordinates p j.1.val j.1.isLt
    rw [ma,mb,←idx]
    rw [ActualBackward.grid_value M p flag l initial.mem _ _ (lp.mem_iff.mpr (List.mem_range.mpr hr)) dom.1.1 hc dom.1.2.1,
        ActualBackward.grid_value M p flag r initial.mem _ _ (rp.mem_iff.mpr (List.mem_range.mpr hr)) dom.1.1 hc dom.1.2.1]

private def witnessP : Parameters := ⟨"Y","T","O",1,1,1⟩
theorem legal_inputsBackward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessP 0 .backward).Inputs,
      IO.FP.admissible witnessP 0 .backward vals ∧ StandardInputs (IO.FP.io witnessP 0 .backward) vals ∧
      ∃ bounds s, (IO.FP.io witnessP 0 .backward).InBounds bounds vals ∧
        (IO.FP.io witnessP 0 .backward).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessP 0 .backward).Inputs := fun i _=>defaultValue (IO.FP.io witnessP 0 .backward).inputs[i].dtype
  let s : State Ext :=
    {mem := fun _ _=>Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io witnessP 0 .backward).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨Nat.one_pos,by decide,?_⟩; intro h; cases h
  · intro i j _; change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 1 at i; fin_cases i; rfl
#axiomsClean equivalenceBackward
#axiomsClean legal_inputsBackward
end
end VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP

namespace VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
private def fprog (eps : Ext) (pid : Nat) : LaunchProgram :=
  {pids := axis0 pid,arguments := [⟨"eps",.real,[],fun _=>eps⟩]}
private def flaunch (M : Algebra Ext) (p : Parameters) (flag side : Bool) (red : Nat) (eps : Ext) (pid : Nat) : Invocation Ext :=
  (fprog eps pid).on (if side then KernelDSL.forwardCandidate p flag red else KernelDSL.forward p flag red) M
private theorem fserialized (p : Parameters) (eps : Ext) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.grid k p.rows [⟨"eps",.real,[],fun _=>eps⟩]] order) :
    ∃ ids : List Nat, ids.Perm (List.range p.rows) ∧ order=ids.map (fun i=>(k,fprog eps i)) :=
  serialization_mapped k (List.range p.rows) (fprog eps) (fun g=>g.pids 0) (fun i=>rfl) order h

private theorem fschedule_run (M : Algebra Ext) (p : Parameters) (flag : Bool) (red : Nat) (eps : Ext)
    (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (flaunch M p flag Bool.false red eps)) s=
      VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms.runSchedule
        (fun row current => run M (forward p flag red).surfaceBody (ActualTile.bindEpsilon eps (ActualProgram.atRow current row))) ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons row rest ih =>
    simp only [List.map_cons,runSchedule,VeriTile.Bench.TritonBenchG.VectorAddition.PointwisePrograms.runSchedule]
    change (run M (KernelDSL.forward p flag red).surfaceBody (ActualTile.bindEpsilon eps (ActualProgram.atRow s row))).bind _=_
    rw [KernelDSL.forward_eq]
    congr 1
    funext t
    exact ih t

private theorem fsource_safe (M : Algebra Ext) (p : Parameters) (flag : Bool) (red : Nat) (eps : Ext)
    (positive : 0<p.block)
    (ids : List Nat) (members : ∀ row∈ids,row<p.rows)
    (bounds : RegionName → Nat) (hy : ∀ i,i<p.rows*p.cols → i<bounds p.Y) (ht : ∀ i,i<p.rows*p.cols → i<bounds p.T)
    (ho : ∀ i,i<outputLength p red → i<bounds p.O) (s : State Ext) :
    ScheduleSafe bounds (ids.map (flaunch M p flag Bool.false red eps)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons row rest ih =>
    refine ⟨?_,fun t _=>ih (fun x hx=>members x (by simp [hx])) t⟩
    change TraceSafe M bounds (KernelDSL.forward p flag red) (ActualTile.bindEpsilon eps (ActualProgram.atRow s row))
    apply ActualSafetyForward.source_safe M p flag red eps (ActualProgram.atRow s row) positive bounds
    · intro col active; exact hy _ (KernelResults.offset_lt p row col (members row (by simp)) active)
    · intro col active; exact ht _ (KernelResults.offset_lt p row col (members row (by simp)) active)
    · intro mode col active
      apply ho; simpa only [outputLength,mode,ite_true] using KernelResults.offset_lt p row col (members row (by simp)) active
    · intro mode
      apply ho; simpa only [outputLength,mode,ite_false] using members row (by simp)

specification equivalenceForward (p : Parameters) (flag : Bool) (red : Nat) (eps : Ext) (R : Rules) :
    originalForward p flag red eps ≡[R] candidateForward p flag red eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (originalForward p flag red eps) (candidateForward p flag red eps) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := fserialized p eps (KernelDSL.forward p flag red) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := fserialized p eps (KernelDSL.forwardCandidate p flag red) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (flaunch M p flag Bool.false red eps) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,flaunch]
  have rs : runsOn (ys vals) M=r.map (flaunch M p flag Bool.true red eps) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,flaunch]
  have hy : ∀ i,i<p.rows*p.cols → i<bounds p.Y := fun i hi=>bounded.2.1 (0 : Fin 2) (⟨i,hi⟩,()) trivial
  have ht : ∀ i,i<p.rows*p.cols → i<bounds p.T := fun i hi=>bounded.2.1 (1 : Fin 2) (⟨i,hi⟩,()) trivial
  have ho : ∀ i,i<outputLength p red → i<bounds p.O := fun i hi=>bounded.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have con := schedule_congruence (flaunch M p flag Bool.false red eps) (flaunch M p flag Bool.true red eps)
      (fun pid st=> (ActualForwardPair.forward_run M p flag red (ActualTile.bindEpsilon eps (ActualProgram.atRow st pid))).symm)
      (fun pid st bounds=>(ActualForwardPair.forward_safe M p flag red bounds (ActualTile.bindEpsilon eps (ActualProgram.atRow st pid))).symm) r initial
  obtain ⟨a,ha,ma⟩ := ActualProgram.schedule_complete M p flag red eps l initial dom.1.1
  obtain ⟨b,hb,mb⟩ := ActualProgram.schedule_complete M p flag red eps r initial dom.1.1
  have frame (t : State Ext) (ids : List Nat) (perm : ids.Perm (List.range p.rows))
      (hm : t.mem=ActualProgram.gridModel M p flag red eps ids initial.mem) :
      (IO.FP.io p red .forward).Frame vals initial t := by
    intro region i outside
    rw [hm]
    apply ActualProgram.grid_frame
    intro row member written
    have hr := List.mem_range.mp (perm.mem_iff.mp member)
    rcases written with ⟨regionEq,position⟩
    have notActive : outputLength p red ≤ i := by
      by_contra! lt
      exact (outside.1 (0 : Fin 1) (⟨i,lt⟩,()) trivial).elim (fun h=>h regionEq) (fun h=>h rfl)
    by_cases mode : red=0
    · simp only [mode,if_true] at position
      have lt : i<p.rows*p.cols := lt_of_lt_of_le position.2
        (by simpa only [Nat.add_mul,Nat.one_mul] using Nat.mul_le_mul_right p.cols (show row+1 ≤ p.rows by omega))
      exact not_lt_of_ge (by simpa only [outputLength,mode,if_true] using notActive) lt
    · simp only [mode,if_false] at position
      subst i
      simp only [outputLength,mode,if_false] at notActive
      omega
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l lp ma,frame b r rp mb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]
    exact fsource_safe M p flag red eps dom.1.1 l (fun i h=>List.mem_range.mp (lp.mem_iff.mp h)) bounds hy ht ho initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact (con.2 bounds).mp (fsource_safe M p flag red eps dom.1.1 r (fun i h=>List.mem_range.mp (rp.mem_iff.mp h)) bounds hy ht ho initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,fschedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,←con.1,fschedule_run]; exact hb
  · intro o j active; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem p.O j.1.val)=mapCell id (b.mem p.O j.1.val)
    have ySep := dom.1.2.2 rfl
    have tSep := dom.1.2.1
    by_cases mode : red=0
    · subst red
      obtain ⟨_,hr,hc,idx⟩ := KernelResults.coordinates p j.1.val j.1.isLt
      rw [ma,mb,←idx]
      rw [ActualProgram.grid_value M p flag eps l initial.mem _ _ (lp.mem_iff.mpr (List.mem_range.mpr hr)) dom.1.1 hc ySep tSep,
          ActualProgram.grid_value M p flag eps r initial.mem _ _ (rp.mem_iff.mpr (List.mem_range.mpr hr)) dom.1.1 hc ySep tSep]
    · have hr : j.1.val<p.rows := by simpa only [outputLength,mode,if_false] using j.1.isLt
      rw [ma,mb,ActualFPGraph.grid_binding M p flag red eps l initial.mem _ (lp.mem_iff.mpr (List.mem_range.mpr hr)) mode ySep tSep,
          ActualFPGraph.grid_binding M p flag red eps r initial.mem _ (rp.mem_iff.mpr (List.mem_range.mpr hr)) mode ySep tSep]

private def witnessForwardP : Parameters := ⟨"Y","T","O",1,1,1⟩
theorem legal_inputsForward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessForwardP 0 .forward).Inputs,
      IO.FP.admissible witnessForwardP 0 .forward vals ∧ StandardInputs (IO.FP.io witnessForwardP 0 .forward) vals ∧
      ∃ bounds s, (IO.FP.io witnessForwardP 0 .forward).InBounds bounds vals ∧
        (IO.FP.io witnessForwardP 0 .forward).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessForwardP 0 .forward).Inputs := fun i _=>defaultValue (IO.FP.io witnessForwardP 0 .forward).inputs[i].dtype
  let s : State Ext :=
    {mem := fun _ _=>Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io witnessForwardP 0 .forward).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨Nat.one_pos,by decide,?_⟩; intro _; decide
  · intro i j _; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalenceForward
#axiomsClean legal_inputsForward
end
end VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP
