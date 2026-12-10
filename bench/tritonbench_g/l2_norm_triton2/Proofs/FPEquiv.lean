import bench.tritonbench_g.l2_norm_triton2.FPEquiv
import bench.tritonbench_g.l2_norm_triton2.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.tritonbench_g.l2_norm_triton1.Proofs.FPEquiv
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.L2NormTriton2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt GridIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private theorem row_eq {N row row' col col' : Nat} (h : col < N) (h' : col' < N)
    (e : row*N+col = row'*N+col') : row = row' ∧ col = col' := by
  have hn : 0 < N := by omega
  have qr (r c : Nat) (hc : c < N) : (r*N+c)/N = r := by
    rw [Nat.mul_comm r N, Nat.mul_add_div hn, Nat.div_eq_of_lt hc, Nat.add_zero]
  have hrow : row = row' := by
    have hq := congrArg (fun x => x / N) e
    change (row*N+col)/N = (row'*N+col')/N at hq
    rw [qr row col h, qr row' col' h'] at hq
    exact hq
  subst row'
  exact ⟨rfl, Nat.add_left_cancel e⟩

private def OutsideRows (ids : List Nat) (N B : Nat) (r : RegionName) (o : Nat) : Prop :=
  r ≠ "DX" ∨ ∀ row ∈ ids, ∀ i : TileIndex [B], i.1.val<N → o ≠ row*N+i.1.val

/-- Direct run of any row order. The invariant includes unchanged initial
input memory, every reached output, and the exact frame of the chosen rows. -/
private theorem rows_run (A : Algebra Ext) (N B : Nat) (eps : Ext)
    (ids : List Nat) (s : State Ext) :
    ∃ t, runSchedule (ids.map (fun row => GridIO.launch A N B row eps)) s = some t ∧
      (∀ row ∈ ids, ∀ col, col<N → col<B →
        t.mem "DX" (row*N+col) = .mk .real (Tile.scalar A N B eps (Tile.inputs s "X" N row) (Tile.inputs s "DY" N row) col)) ∧
      (∀ r o, OutsideRows ids N B r o → t.mem r o = s.mem r o) := by
  induction ids generalizing s with
  | nil =>
    exact ⟨s,rfl,by simp,fun _ _ _ => rfl⟩
  | cons first rest ih =>
    let middle := (Tile.sourceRun A N B first eps s).val
    have hm : (GridIO.launch A N B first eps).run s = some middle :=
      (Tile.sourceRun A N B first eps s).property
    obtain ⟨t,ran,outputs,frame⟩ := ih middle
    refine ⟨t, ?_, ?_, ?_⟩
    · simp only [List.map_cons,runSchedule,hm,Option.bind_some]; exact ran
    · intro row hrow col hc hb
      by_cases hr : row ∈ rest
      · have inputEq : Tile.inputs middle "X" N row = Tile.inputs s "X" N row := by
          funext i
          change (middle.mem "X" (row*N+i)).read .real = (s.mem "X" (row*N+i)).read .real
          rw [show middle.mem "X" (row*N+i) = s.mem "X" (row*N+i) from
            Tile.frame A N B first eps s "X" (row*N+i) (Or.inl (by decide))]
        have gradientEq : Tile.inputs middle "DY" N row = Tile.inputs s "DY" N row := by
          funext i
          change (middle.mem "DY" (row*N+i)).read .real = (s.mem "DY" (row*N+i)).read .real
          rw [show middle.mem "DY" (row*N+i) = s.mem "DY" (row*N+i) from
            Tile.frame A N B first eps s "DY" (row*N+i) (Or.inl (by decide))]
        rw [outputs row hr col hc hb, inputEq, gradientEq]
      · have eq : row = first := (List.mem_cons.mp hrow).resolve_right hr
        subst row
        have unchanged : t.mem "DX" (first*N+col) = middle.mem "DX" (first*N+col) := by
          apply frame
          right
          intro row mem i active eq
          have same := (row_eq hc active eq).1
          exact hr (same ▸ mem)
        rw [unchanged]
        exact Tile.readback A N B first eps s (⟨col,hb⟩,PUnit.unit) hc
    · intro r o outside
      have hrest : OutsideRows rest N B r o :=
        outside.imp id (fun h row hr => h row (List.mem_cons_of_mem _ hr))
      have hfirst : r ≠ "DX" ∨ ∀ i : TileIndex [B], i.1.val<N → o ≠ first*N+i.1.val :=
        outside.imp id (fun h => h first (by simp))
      rw [frame r o hrest]
      exact Tile.frame A N B first eps s r o hfirst

private theorem candidate_run_rows (A : Algebra Ext) (N B : Nat) (eps : Ext)
    (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (fun row => GridIO.candidateLaunch A N B row eps)) s =
      runSchedule (ids.map (fun row => GridIO.launch A N B row eps)) s := by
  induction ids generalizing s with
  | nil => rfl
  | cons row rest ih =>
    simp only [List.map_cons,runSchedule,GridIO.candidate_run]
    cases (GridIO.launch A N B row eps).run s <;> simp [ih]

private theorem safe_rows (A : Algebra Ext) (N B : Nat) (eps : Ext)
    (rows : Nat) (ids : List Nat) (hids : ∀ row ∈ ids, row < rows)
    (bounds : RegionName → Nat)
    (hx : ∀ row col, row < rows → col < N → row*N+col < bounds "X")
    (hg : ∀ row col, row < rows → col < N → row*N+col < bounds "DY")
    (hy : ∀ row col, row < rows → col < N → row*N+col < bounds "DX")
    (v : Bool) (s : State Ext) :
    ScheduleSafe bounds ((ids.map fun row =>
      if v then GridIO.candidateLaunch A N B row eps else GridIO.launch A N B row eps)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons row rest ih =>
    have hr := hids row (by simp)
    refine ⟨?_,fun t _ => ih (fun r h => hids r (List.mem_cons_of_mem _ h)) t⟩
    cases v
    · exact Tile.source_traceSafe A N B row eps bounds s (fun j hj => hx row j.val hr hj) (fun j hj => hg row j.val hr hj) (fun j hj => hy row j.val hr hj)
    · exact Tile.commuted_traceSafe A N B row eps bounds s (fun j hj => hx row j.val hr hj) (fun j hj => hg row j.val hr hj) (fun j hj => hy row j.val hr hj)

private def prog (N B : Nat) (eps : Ext) (row : Nat) : LaunchProgram :=
  programOf (GridIO.launch Exact.back N B row eps) [⟨"eps", .real, [], fun _ => eps⟩]

private theorem serialized_rows (N B rows : Nat) (eps : Ext) (k : ComputeKernel)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (GridIO.schedule Exact.back rows N B eps)] order) :
    ∃ ids : List Nat, ids.Perm (List.range rows) ∧
      order = ids.map (fun row => (k,prog N B eps row)) := by
  obtain ⟨ps,perm,rfl⟩ := (serialization_launch _ _).mp h
  have hs : ps.Perm ((List.range rows).map (prog N B eps)) := by
    simpa [KernelLaunch.ofInvocations, GridIO.schedule, GridIO.launch, prog, List.map_map] using perm
  let ids := ps.map (fun g => g.pids 0)
  have hperm : ids.Perm (List.range rows) := by
    have hmap := hs.map (fun g => g.pids 0)
    simpa [ids,prog,programOf,GridIO.launch,List.map_map,Function.comp_def] using hmap
  have eq : ids.map (prog N B eps) = ps := by
    calc
      ids.map (prog N B eps) = ps.map (fun g => prog N B eps (g.pids 0)) := by
        simp [ids,List.map_map,Function.comp_def]
      _ = ps.map id := by
        apply List.map_congr_left
        intro g hg
        obtain ⟨row,_,rfl⟩ := List.mem_map.mp (hs.subset hg)
        simp [prog,programOf,GridIO.launch]
      _ = ps := List.map_id _
  refine ⟨ids,hperm,?_⟩
  calc
    ps.map (fun g => (k,g)) = (ids.map (prog N B eps)).map (fun g => (k,g)) :=
      congrArg (List.map (fun g => (k,g))) eq.symm
    _ = ids.map (fun row => (k,prog N B eps row)) := by simp [List.map_map,Function.comp_def]

/-- Both arbitrary independent full-grid serializations are connected to the
same initial-state row values. Even columns outside B preserve the initial
cell; no missing-coverage assumption is imposed on the public goal. -/
specification equivalenceBackward (rows N B : Nat) (eps : Ext) (R : Rules) :
    originalBackward rows N B eps ≡[R] candidateBackward rows N B eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (originalBackward rows N B eps) (candidateBackward rows N B eps) rfl
  intro A allowed xs ys hxs hys vals dom bounds inb initial cells
  obtain ⟨leftRows,leftPerm,leftEq⟩ := serialized_rows N B rows eps (backward N B) (xs vals) (hxs vals)
  obtain ⟨rightRows,rightPerm,rightEq⟩ := serialized_rows N B rows eps (backwardCommuted N B) (ys vals) (hys vals)
  have leftSchedule : runsOn (xs vals) A = leftRows.map (fun row => GridIO.launch A N B row eps) := by
    rw [leftEq]
    simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,GridIO.launch]
  have rightSchedule : runsOn (ys vals) A = rightRows.map (fun row => GridIO.candidateLaunch A N B row eps) := by
    rw [rightEq]
    simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,GridIO.launch,GridIO.candidateLaunch]
  have hleft row (hr : row ∈ leftRows) : row < rows := List.mem_range.mp (leftPerm.subset hr)
  have hright row (hr : row ∈ rightRows) : row < rows := List.mem_range.mp (rightPerm.subset hr)
  obtain ⟨hx,hg,hy⟩ := GridIO.io_bounds A rows N B eps vals bounds inb
  obtain ⟨a,ha,va,fa⟩ := rows_run A N B eps leftRows initial
  obtain ⟨b,hb,vb,fb⟩ := rows_run A N B eps rightRows initial
  have frame_of_io (ids : List Nat) (hid : ∀ row ∈ ids, row < rows)
      (r : RegionName) (o : Nat) (h : (IO.FP.io Bool.true rows N B eps).Outside vals r o) :
      OutsideRows ids N B r o := by
    have hh : GridIO.Outside rows N r o := GridIO.io_outside A rows N B eps vals r o h
    rcases hh with different | bound
    · exact Or.inl different
    · right
      intro row hr i active eq
      have hlt := VeriTile.Bench.Lemmas.IndexBounds.row_major_lt (m := N) (n := rows)
        (a := row) (b := i.1.val) (hid row hr) active
      omega
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial
    rw [leftSchedule]
    exact safe_rows A N B eps rows leftRows hleft bounds hx hg hy Bool.false initial
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial
    rw [rightSchedule]
    exact safe_rows A N B eps rows rightRows hright bounds hx hg hy Bool.true initial
  · change runSchedule (runsOn (xs vals) A) initial = some a
    rw [leftSchedule]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial = some b
    rw [rightSchedule,candidate_run_rows]; exact hb
  · intro o j active
    change Fin 1 at o
    fin_cases o
    change mapCell id (a.mem "DX" (j.1.val*N+j.2.1.val)) =
      mapCell id (b.mem "DX" (j.1.val*N+j.2.1.val))
    have hrow := j.1.isLt
    have hcol := j.2.1.isLt
    by_cases hc : j.2.1.val < B
    · rw [va j.1.val (leftPerm.symm.subset (List.mem_range.mpr hrow)) j.2.1.val hcol hc,
          vb j.1.val (rightPerm.symm.subset (List.mem_range.mpr hrow)) j.2.1.val hcol hc]
    · have outside (ids : List Nat) : OutsideRows ids N B "DX" (j.1.val*N+j.2.1.val) := by
        right
        intro row hr i active eq
        have he := (row_eq hcol active eq).2
        have hi := i.1.isLt
        omega
      rw [fa _ _ (outside leftRows), fb _ _ (outside rightRows)]
  · intro r o h
    exact fa r o (frame_of_io leftRows hleft r o h)
  · intro r o h
    exact fb r o (frame_of_io rightRows hright r o h)

theorem legal_inputsBackward (rows N B : Nat) (eps : Ext) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Bool.true rows N B eps).Inputs,
      IO.FP.admissible Bool.true rows N B eps vals ∧ StandardInputs (IO.FP.io Bool.true rows N B eps) vals ∧
      ∃ bounds s, (IO.FP.io Bool.true rows N B eps).InBounds bounds vals ∧
        (IO.FP.io Bool.true rows N B eps).InputCells vals s := by
  classical
  let vals : (IO.FP.io Bool.true rows N B eps).Inputs := fun i _ => defaultValue (IO.FP.io Bool.true rows N B eps).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Bool.true rows N B eps).buffers then rows*N else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 2 at i
      fin_cases i <;>
        (change j.1.val*N+j.2.1.val < rows*N
         exact VeriTile.Bench.Lemmas.IndexBounds.row_major_lt (m := N) (n := rows) j.1.isLt j.2.1.isLt)
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change j.1.val*N+j.2.1.val < rows*N
      exact VeriTile.Bench.Lemmas.IndexBounds.row_major_lt (m := N) (n := rows) j.1.isLt j.2.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputsBackward
#axiomsClean equivalenceBackward

/-- The actual forward sources, full grid and IO are definitionally identical
to the already proved L2NormTriton1 pair. -/
specification equivalenceForward (rows N B : Nat) (eps : Ext) (R : Rules) :
    originalForward rows N B eps ≡[R] candidateForward rows N B eps :=
  L2NormTriton1.RoundedFP.equivalence rows N B eps R

theorem legal_inputsForward (rows N B : Nat) (eps : Ext) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Bool.false rows N B eps).Inputs,
      IO.FP.admissible Bool.false rows N B eps vals ∧ StandardInputs (IO.FP.io Bool.false rows N B eps) vals ∧
      ∃ bounds s, (IO.FP.io Bool.false rows N B eps).InBounds bounds vals ∧
        (IO.FP.io Bool.false rows N B eps).InputCells vals s :=
  L2NormTriton1.RoundedFP.legal_inputs rows N B eps

#axiomsClean equivalenceForward
#axiomsClean legal_inputsForward
end
end VeriTile.Bench.Repairs.L2NormTriton2.RoundedFP
