import bench.tritonbench_g.token_attn_mistral.FPEquiv
import bench.tritonbench_g.token_attn_mistral.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.TokenAttnMistralGridYChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt TokenAttnMistral
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
private def sumPrimitive (M : Algebra Ext) : SumPrimitive Ext where
  apply := fun p {_} ax keep xs => (M.reduceSumTyped p .fp32 ax keep xs).getD (fun _=>Ext.fin 0)
private theorem withSum_eq (r : Rounding) (plans : Plans) :
    withSum (RoundedKernelPair.backend r plans) (sumPrimitive (RoundedKernelPair.backend r plans)) = RoundedKernelPair.backend r plans := by
  let M := RoundedKernelPair.backend r plans
  have eq : (withSum M (sumPrimitive M)).reduceSumTyped = M.reduceSumTyped := by
    funext p d sh ax keep xs
    cases d <;> rfl
  unfold withSum
  calc
    _ = { M with reduceSumTyped := M.reduceSumTyped } := congrArg (fun f => {M with reduceSumTyped := f}) eq
    _ = M := by cases M; rfl

private def prog (pid : Grid.PID) : LaunchProgram :=
  { clearRegisters := Bool.true, pids := fun ax=>if ax=0 then pid.1 else if ax=1 then pid.2 else 0,
    numPids := some fun _=>0 }
private theorem serialized (k : ComputeKernel) (work : List Grid.PID) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [launch k work] order) :
    ∃ ids : List Grid.PID, ids.Perm work ∧ order=ids.map (fun i => (k,prog i)) := by
  exact serialization_mapped k work prog (fun g => (g.pids 0,g.pids 1))
    (fun i => by cases i; simp [prog]) order h
private theorem grid_result (M : Algebra Ext) (S : SumPrimitive Ext) (p : Parameters)
    (work : List Grid.PID) (counts : Fin work.length → Nat) (vals : (IO.FP.io p work counts).Inputs)
    (adm : IO.FP.admissible p work counts vals) (initial : State Ext)
    (binding : (IO.program M S p work counts).InputBinding vals initial) (bounds : RegionName → Nat)
    (bounded : (IO.FP.io p work counts).InBounds bounds vals) (order : List Grid.PID) (perm : order.Perm work) :
    ScheduleSafe bounds (order.map (IO.launch M S p)) initial ∧
      ∃ t, runSchedule (order.map (IO.launch M S p)) initial=some t ∧
        (∀ j : Fin work.length, ∀ d : Fin p.width, t.mem p.output (Grid.offset p work[j] (d,())) = Cell.mk .fp32 (outputValues M S p (Grid.state initial.mem work[j]) (d,()))) ∧
        (IO.FP.io p work counts).Frame vals initial t := by
  have f := Binding.facts M S p work counts vals adm.2.2 initial binding
  refine ⟨IOSafety.schedule M S p work counts vals bounds bounded adm.1 order (fun _ h=>perm.subset h) initial f,?_⟩
  have metadata : ∀ pid∈order, ValidMetadata p (Grid.state initial.mem pid) := by
    intro pid member
    obtain ⟨j,hj⟩ := List.mem_iff_get.mp (perm.subset member)
    change work[j]=pid at hj
    exact hj ▸ f.valid j
  have unique : Grid.Unique p order := by
    intro e he f hf eq
    exact adm.2.1 e ((Grid.mem_events p work e).mpr (perm.subset ((Grid.mem_events p order e).mp he))) f ((Grid.mem_events p work f).mpr (perm.subset ((Grid.mem_events p order f).mp hf))) eq
  obtain ⟨t,ran,mem⟩ := IOExecution.complete M S p order initial adm.1 metadata
  obtain ⟨final,grid,_,values,frame⟩ := Grid.whole M S p order initial.mem adm.1 unique metadata
  rw [Grid.complete M S p order initial.mem adm.1 metadata] at grid
  injection grid with eq
  have finalMem : t.mem=final := mem.trans eq
  refine ⟨t,ran,?_,?_⟩
  · intro j d
    rw [finalMem]
    exact values (work[j],d,()) ((Grid.mem_events p order _).mpr (perm.mem_iff.mpr (List.getElem_mem _)))
  · intro r o outside
    rw [finalMem]
    apply frame
    by_cases same : r=p.output
    · right
      intro e he
      obtain ⟨j,hj⟩ := List.mem_iff_get.mp (perm.subset ((Grid.mem_events p order e).mp he))
      change work[j]=e.1 at hj
      have h := outside.1 (0 : Fin 1) (j,e.2.1,()) trivial
      have h' : r≠p.output ∨ o≠Grid.offset p work[j] (e.2.1,()) := h
      simpa [same,hj] using h'
    · exact Or.inl same

specification equivalence (p : Parameters) (work : List Grid.PID) (counts : Fin work.length → Nat) (R : Rules) : original p work counts ≡[R] candidate p work counts := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original p work counts) (candidate p work counts) rfl
    (fun M=>withSum M (sumPrimitive M)=M) withSum_eq
  intro M sumEq allowed xs ys hxs hys vals dom bounds bounded initial cells
  let S := sumPrimitive M
  obtain ⟨l,lp,le⟩ := serialized (kernel p) work (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized (affineKernel p) work (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (IO.launch M S p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.launch,S,sumEq]
  have rs : runsOn (ys vals) M=r.map (IO.affineLaunch M S p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.affineLaunch,IO.launch,S,sumEq]
  have il : (IO.program M S p work counts).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := grid_result M S p work counts vals dom.1 initial il bounds bounded l lp
  obtain ⟨sr,b,hb,vb,fb⟩ := grid_result M S p work counts vals dom.1 initial il bounds bounded r rp
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (AffineEquivalence.schedule_safety M S p r bounds initial).mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact (AffineEquivalence.schedule_execution M S p r initial).symm.trans hb
  · intro o j active; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem p.output (Grid.offset p work[j.1] (j.2.1,()))) = mapCell id (b.mem p.output (Grid.offset p work[j.1] (j.2.1,())))
    rw [va j.1 j.2.1,vb j.1 j.2.1]

private def witnessParameters : Parameters :=
  ⟨"Prob","V","Out",⟨"Tokens"⟩,⟨"Request"⟩,⟨"Start"⟩,⟨"Length"⟩,⟨"AttnLength"⟩,"Unused",1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1⟩
private def witnessWork : List Grid.PID := [(0,0)]
private def counts : Fin witnessWork.length → Nat := fun _ => 0
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters witnessWork counts).Inputs,
      IO.FP.admissible witnessParameters witnessWork counts vals ∧ StandardInputs (IO.FP.io witnessParameters witnessWork counts) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters witnessWork counts).InBounds bounds vals ∧ (IO.FP.io witnessParameters witnessWork counts).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessParameters witnessWork counts).Inputs := fun i _ => defaultValue (IO.FP.io witnessParameters witnessWork counts).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r="Length" ∨ r="Start" ∨ r="Tokens" ∨ r="Request" ∨ r="AttnLength" then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessParameters witnessWork counts).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨?_,?_,?_⟩
    · intro reg h; rcases h with h|h|h|h|h|h|h <;> subst reg <;> decide
    · intro e he f hf eq
      have de := List.mem_singleton.mp ((Grid.mem_events _ _ e).mp he)
      have df := List.mem_singleton.mp ((Grid.mem_events _ _ f).mp hf)
      apply Prod.ext
      · exact de.trans df.symm
      · change (show TileIndex [1] from e.2)=f.2
        exact Subsingleton.elim _ _
    · exact ⟨fun _=>rfl,fun _=>Int.le_refl 0,fun _=>Int.le_refl 0,fun _=>Int.le_refl 0,fun _ _ _ _=>Int.le_refl 0⟩
  · intro i j h; change Fin 7 at i; fin_cases i
    · trivial
    · trivial
    · trivial
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j h; change Fin 7 at i; fin_cases i
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · exact False.elim (Nat.not_lt_zero _ h.1.2)
      · exact False.elim (Nat.not_lt_zero _ h.2)
      · exact False.elim (Nat.not_lt_zero _ h.1.2)
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j h; change Fin 7 at i; fin_cases i
    · rfl
    · rfl
    · rfl
    · rfl
    · exact False.elim (Nat.not_lt_zero _ h.1.2)
    · exact False.elim (Nat.not_lt_zero _ h.2)
    · exact False.elim (Nat.not_lt_zero _ h.1.2)
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.TokenAttnMistralGridYChecked.RoundedFP
