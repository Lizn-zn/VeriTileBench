import bench.tritonbench_g.l2_norm_bwd.FPEquiv
import bench.tritonbench_g.l2_norm_bwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.L2NormBwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
private def OutsideRows (layout : Strides) (ids : List Nat) (N B : Nat) (r : RegionName) (o : Nat) : Prop :=
  r ≠ "DX" ∨ ∀ row ∈ ids, ∀ i : TileIndex [B], i.1.val<N → o ≠ row*layout.dxRow+i.1.val*layout.dxCol

private theorem rows_run (M : Algebra Ext) (layout : Strides) (rows N B : Nat) (eps : Ext)
    (cover : N ≤ B) (unique : OutputUnique layout rows N)
    (ids : List Nat) (hids : ∀ row ∈ ids, row < rows) (s : State Ext) :
    ∃ t, runSchedule (ids.map (fun row => invocation M layout N B row eps)) s = some t ∧
      (∀ row ∈ ids, ∀ col, col<N →
        t.mem "DX" (row*layout.dxRow+col*layout.dxCol) = .mk .real
          (Tile.scalar M N B eps (Tile.input s "X" row layout.xRow layout.xCol)
             (Tile.input s "DY" row layout.dyRow layout.dyCol) col)) ∧
      (∀ r o, OutsideRows layout ids N B r o → t.mem r o = s.mem r o) := by
  induction ids generalizing s with
  | nil => exact ⟨s,rfl,by simp,fun _ _ _ => rfl⟩
  | cons first rest ih =>
    have hfirst := hids first (by simp)
    have hrange : ∀ row ∈ rest, row<rows := fun row h => hids row (List.mem_cons_of_mem _ h)
    let middle := (Tile.sourceRun M layout N B first eps s).val
    have hm : (invocation M layout N B first eps).run s = some middle := (Tile.sourceRun M layout N B first eps s).property
    obtain ⟨t,ran,outputs,frame⟩ := ih hrange middle
    refine ⟨t,?_,?_,?_⟩
    · simp only [List.map_cons,runSchedule,hm,Option.bind_some]; exact ran
    · intro row hrow col hc
      by_cases hr : row ∈ rest
      · have hx : Tile.input middle "X" row layout.xRow layout.xCol=Tile.input s "X" row layout.xRow layout.xCol := by
          funext j
          exact congrArg (Cell.read .real) (Tile.frame M layout N B first eps s "X" _ (Or.inl (by decide)))
        have hy : Tile.input middle "DY" row layout.dyRow layout.dyCol=Tile.input s "DY" row layout.dyRow layout.dyCol := by
          funext j
          exact congrArg (Cell.read .real) (Tile.frame M layout N B first eps s "DY" _ (Or.inl (by decide)))
        rw [outputs row hr col hc,hx,hy]
      · have eq : row = first := (List.mem_cons.mp hrow).resolve_right hr
        subst row
        rw [frame "DX" _ (Or.inr (fun row mem i active equal =>
          hr ((unique first col row i.1.val hfirst hc (hrange row mem) active equal).1.symm ▸ mem)))]
        apply Tile.readback M layout N B first eps s (⟨col,lt_of_lt_of_le hc cover⟩,()) hc
        intro a b ha hb equal
        exact (unique first a first b hfirst ha hfirst hb (congrArg (first*layout.dxRow+·) equal)).2
    · intro r o outside
      have hrest : OutsideRows layout rest N B r o := outside.imp id (fun h row hr => h row (List.mem_cons_of_mem _ hr))
      rw [frame r o hrest]
      exact Tile.frame M layout N B first eps s r o (outside.imp id (fun h => h first (by simp)))

private theorem candidate_run_rows (M : Algebra Ext) (layout : Strides) (N B : Nat) (eps : Ext)
    (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (fun row => FPEquiv.candidateInvocation M layout N B row eps)) s =
      runSchedule (ids.map (fun row => invocation M layout N B row eps)) s := by
  induction ids generalizing s with
  | nil => rfl
  | cons row rest ih =>
    simp only [List.map_cons,runSchedule,←ProgramPair.invocation_run_eq]
    cases (invocation M layout N B row eps).run s <;> simp [ih]

private theorem safe_rows (M : Algebra Ext) (layout : Strides) (rows N B : Nat) (eps : Ext)
    (ids : List Nat) (hids : ∀ row ∈ ids, row < rows) (bounds : RegionName → Nat)
    (vals : (IO.FP.io layout rows N B eps).Inputs) (hb : (IO.FP.io layout rows N B eps).InBounds bounds vals)
    (v : Bool) (s : State Ext) :
    ScheduleSafe bounds (ids.map (fun row => if v then FPEquiv.candidateInvocation M layout N B row eps else invocation M layout N B row eps)) s := by
  change (FPEquiv.originalIO M layout rows N B eps).InBounds bounds vals at hb
  induction ids generalizing s with
  | nil => trivial
  | cons row rest ih =>
    have hr := hids row (by simp)
    refine ⟨?_,fun t _ => ih (fun r h => hids r (List.mem_cons_of_mem _ h)) t⟩
    have hs : (invocation M layout N B row eps).Safe bounds s := by
      apply Tile.source_traceSafe
      · intro j hj
        exact hb.2.1 ⟨0,by simp [sourceIO,inputs,FPEquiv.originalIO]⟩ (⟨row,hr⟩,⟨j.val,hj⟩,()) trivial
      · intro j hj
        exact hb.2.1 ⟨1,by simp [sourceIO,inputs,FPEquiv.originalIO]⟩ (⟨row,hr⟩,⟨j.val,hj⟩,()) trivial
      · intro j hj
        exact hb.2.2.1 ⟨0,by simp [sourceIO,FPEquiv.originalIO]⟩ (⟨row,hr⟩,⟨j.val,hj⟩,()) trivial
    cases v
    · exact hs
    · exact (ProgramPair.invocation_safe_iff M layout N B row eps bounds s).mp hs

private def prog (layout : Strides) (N B : Nat) (eps : Ext) (row : Nat) : LaunchProgram :=
  programOf (invocation Exact.back layout N B row eps) [⟨"eps", .real, [], fun _ => eps⟩]

private theorem serialized_rows (layout : Strides) (N B rows : Nat) (eps : Ext) (k : ComputeKernel)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (schedule Exact.back layout rows N B eps)] order) :
    ∃ ids : List Nat, ids.Perm (List.range rows) ∧ order = ids.map (fun row => (k,prog layout N B eps row)) := by
  exact serialization_mapped k (List.range rows) (prog layout N B eps)
    (fun g => g.pids 0) (fun row => by simp [prog,programOf,invocation]) order
    (by simpa [KernelLaunch.ofInvocations,schedule,invocation,prog,List.map_map] using h)

specification equivalence (layout : Strides) (rows N B : Nat) (eps : Ext) (R : Rules) :
    original layout rows N B eps ≡[R] candidate layout rows N B eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original layout rows N B eps) (candidate layout rows N B eps) rfl
  intro M allowed xs ys hxs hys vals dom bounds inb initial cells
  obtain ⟨leftRows,leftPerm,leftEq⟩ := serialized_rows layout N B rows eps (source layout N B) (xs vals) (hxs vals)
  obtain ⟨rightRows,rightPerm,rightEq⟩ := serialized_rows layout N B rows eps (L2NormBwd.indexCommuted layout N B) (ys vals) (hys vals)
  have leftSchedule : runsOn (xs vals) M = leftRows.map (fun row => invocation M layout N B row eps) := by
    rw [leftEq]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,invocation]
  have rightSchedule : runsOn (ys vals) M = rightRows.map (fun row => FPEquiv.candidateInvocation M layout N B row eps) := by
    rw [rightEq]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,invocation,FPEquiv.candidateInvocation]
  have hleft row (hr : row ∈ leftRows) : row < rows := List.mem_range.mp (leftPerm.subset hr)
  have hright row (hr : row ∈ rightRows) : row < rows := List.mem_range.mp (rightPerm.subset hr)
  have cover : N≤B := dom.1.1
  have unique : OutputUnique layout rows N := dom.1.2
  obtain ⟨a,ha,va,fa⟩ := rows_run M layout rows N B eps cover unique leftRows hleft initial
  obtain ⟨b,hb,vb,fb⟩ := rows_run M layout rows N B eps cover unique rightRows hright initial
  have frame_of_io (ids : List Nat) (hid : ∀ row ∈ ids, row<rows) (r : RegionName) (o : Nat) (h : (IO.FP.io layout rows N B eps).Outside vals r o) : OutsideRows layout ids N B r o := by
    have hh : PublicIO.Outside layout rows N r o := PublicIO.outside_of_io M id (fun _ => id) layout rows N B eps vals r o h
    exact hh.imp id (fun g row hr i hi => g row i.1.val (hid row hr) hi)
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [leftSchedule]; exact safe_rows M layout rows N B eps leftRows hleft bounds vals inb Bool.false initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rightSchedule]; exact safe_rows M layout rows N B eps rightRows hright bounds vals inb Bool.true initial
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [leftSchedule]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rightSchedule,candidate_run_rows]; exact hb
  · intro o j _
    change Fin 1 at o
    fin_cases o
    change mapCell id (a.mem "DX" (j.1.val*layout.dxRow+j.2.1.val*layout.dxCol)) = mapCell id (b.mem "DX" (j.1.val*layout.dxRow+j.2.1.val*layout.dxCol))
    rw [va j.1.val (leftPerm.symm.subset (List.mem_range.mpr j.1.isLt)) j.2.1.val j.2.1.isLt,
        vb j.1.val (rightPerm.symm.subset (List.mem_range.mpr j.1.isLt)) j.2.1.val j.2.1.isLt]
  · intro r o h; exact fa r o (frame_of_io leftRows hleft r o h)
  · intro r o h; exact fb r o (frame_of_io rightRows hright r o h)

private def witnessLayout : Strides := ⟨1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessLayout 1 1 1 (.fin 1)).Inputs,
      IO.FP.admissible witnessLayout 1 1 1 (.fin 1) vals ∧ StandardInputs (IO.FP.io witnessLayout 1 1 1 (.fin 1)) vals ∧
      ∃ bounds s, (IO.FP.io witnessLayout 1 1 1 (.fin 1)).InBounds bounds vals ∧
        (IO.FP.io witnessLayout 1 1 1 (.fin 1)).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessLayout 1 1 1 (.fin 1)).Inputs := fun i _ => defaultValue (IO.FP.io witnessLayout 1 1 1 (.fin 1)).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessLayout 1 1 1 (.fin 1)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨by decide,?_⟩
    intro row col row' col' hr hc hr' hc' _
    omega
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 2 at i
      fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;>
        have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change Fin 1 × Fin 1 × PUnit at j
      have eq : j=(0,0,()) := Subsingleton.elim _ _
      subst j; decide
    · intro i; exact i.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.L2NormBwd.RoundedFP
