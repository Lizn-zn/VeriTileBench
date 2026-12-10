import bench.tritonbench_g.llama_ff_triton.FPEquiv
import bench.tritonbench_g.llama_ff_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LlamaFFScalarCast.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Execution
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

theorem same_source (M : Algebra Ext) (p : Parameters) (s : State Ext) :
    exec M (source p) s=exec M (PairSource.candidate p) s ∧
    ∀ bounds,TraceSafe M bounds (source p) s ↔ TraceSafe M bounds (PairSource.candidate p) s :=
  ⟨PairSource.exact M p s,fun b=>PairSource.safe_iff M p s b⟩

theorem no_strong_refutation (p : Parameters) :
    ¬ ((original p).pair (candidate p)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys := ps.map fun g => (PairSource.candidate p,g)
  have hy : Serialization ((candidate p).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun g:LaunchProgram=>g.on (source p) (RoundedKernelPair.backend r plans))
      (fun g:LaunchProgram=>g.on (PairSource.candidate p) (RoundedKernelPair.backend r plans))
      (fun g t=>(same_source _ p ((g.on (source p) (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun g t b=>(same_source _ p ((g.on (source p) (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

def witnessParameters : Parameters := ⟨1,1,1,Bool.true,1⟩
def witnessValues : (IO.FP.io witnessParameters).Inputs := fun i _ => defaultValue _
def witnessBounds (r : RegionName) : Nat := if r∈(["A","W1","W3","RMS","OUT"]:List RegionName) then 1 else 0
def witnessState : State Ext where
  mem:=fun r o=>if r="A" then .mk .fp16 (.fin 0) else
    if r="W1" ∧ o=1 then .mk .int 200 else .mk .int 0
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

/-- The new read-footprint port binding does not constrain unused integer
cells. The Legacy global byte predicate cannot be inferred from it. -/
theorem global_byte_gap :
    AdmitsTable nearestExactSingle ∧
    IO.FP.admissible witnessParameters witnessValues ∧
    StandardInputs (IO.FP.io witnessParameters) witnessValues ∧
    (IO.FP.io witnessParameters).InBounds witnessBounds witnessValues ∧
    (IO.FP.io witnessParameters).InputCells witnessValues witnessState ∧
    Grid.count witnessParameters=1 ∧ ¬ByteValues witnessState := by
  refine ⟨nearestExactSingle_admitsTable,?_,?_,?_,?_,rfl,?_⟩
  · refine ⟨?_,?_,?_⟩
    all_goals intro j; rfl
  · intro i j _
    change Fin 7 at i
    fin_cases i
    all_goals first | trivial | exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉(["A","W1","W3","RMS","OUT"]:List RegionName) at h
      simp [witnessBounds,h]
    · intro i j _
      change Fin 7 at i
      fin_cases i
      all_goals first | exact Fin.elim0 j.1 | (rcases j with ⟨k,t⟩; cases t; change Fin 1 at k; have he : k=(0 : Fin 1):=Fin.eq_zero k; subst k; change 0 < 1; decide)
    · intro o j _
      change Fin 1 at o
      fin_cases o
      have x : j.1.val=0:=congrArg Fin.val (Fin.eq_zero j.1)
      have y : j.2.1.val=0:=congrArg Fin.val (Fin.eq_zero j.2.1)
      change 1*j.1.val+j.2.1.val < 1
      simp [x,y]
    · intro k; exact k.elim0
  · intro i j _
    change Fin 7 at i
    fin_cases i
    all_goals first | exact Fin.elim0 j.1 | (rcases j with ⟨k,t⟩; cases t; change Fin 1 at k; have he : k=(0 : Fin 1):=Fin.eq_zero k; subst k; rfl)
  · intro ok
    have bad := ok "W1" (by simp) 1
    change Bool.false=Bool.true at bad
    contradiction

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean global_byte_gap
end
end VeriTile.Bench.Repairs.LlamaFFScalarCast.RoundedFP
