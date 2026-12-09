import bench.tritonbench_g.swiglu_backward.FPEquiv
import bench.tritonbench_g.swiglu_backward.Proofs.GridEquivalence
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.SwigluBackward.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.SwigluBackward Whole
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def prog (tile : Nat × Nat) : LaunchProgram :=
  { pids := fun ax => if ax=0 then tile.1 else if ax=1 then tile.2 else 0 }

private theorem serialized_tiles (c : Layout) (B : Nat) (k : ComputeKernel)
    (order : List (ComputeKernel × LaunchProgram)) (h : Serialization [launch k c B] order) :
    ∃ tiles : List (Nat × Nat), tiles.Perm (grid c B) ∧ order = tiles.map (fun t => (k,prog t)) := by
  exact serialization_mapped k (grid c B) prog (fun g => (g.pids 0,g.pids 1))
    (fun t => by cases t; rfl) order (by simpa [launch,prog] using h)

specification equivalence (c : Layout) (B : Nat) (recompute : Bool) (R : Rules) :
    original c B recompute ≡[R] candidate c B recompute := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c B recompute) (candidate c B recompute) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨lt,lp,le⟩ := serialized_tiles c B (c.source B recompute) (xs vals) (hxs vals)
  obtain ⟨rt,rp,re⟩ := serialized_tiles c B (swiglu_bwd_commutedKernel c.X c.Y c.DOUT c.OUT c.DX c.DY c.sx c.sy c.sd c.so c.sdx c.sdy c.cols B recompute) (ys vals) (hys vals)
  have leftSchedule : runsOn (xs vals) M = lt.map (IO.invocation M c B recompute) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.invocation,Layout.source]
  have rightSchedule : runsOn (ys vals) M = rt.map (IO.commutedInvocation M c B recompute) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.commutedInvocation]
  have bl : (IO.swigluIO M id id c B recompute lt).InBounds bounds vals := bounded
  have br : (IO.commuted M id id c B recompute rt).toProgramIO.InBounds bounds vals := bounded
  have il : (IO.swigluIO M id id c B recompute lt).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (IO.commuted M id id c B recompute rt).toProgramIO.InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨ls,a,ha,va,fa⟩ := IOProof.implements M id id (scalar M) (fun _ _ _ _ => rfl) c B recompute dom.1.1 dom.1.2 lt lp vals trivial bounds bl initial il
  obtain ⟨rs,b,hb,vb,fb⟩ := GridEquivalence.candidate_implements M id id c B recompute dom.1.1 dom.1.2 rt rp vals trivial bounds br initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [leftSchedule]; exact ls
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rightSchedule]; exact rs
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [leftSchedule]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rightSchedule]; exact hb
  · intro o j active; exact (va o j active).trans (vb o j active).symm

private def witnessLayout : Layout := ⟨"X","Y","DOUT","DX","DY","OUT",1,1,1,1,1,1,1,1⟩
theorem legal_inputs (recompute : Bool) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessLayout 1 recompute).Inputs,
      IO.FP.admissible witnessLayout 1 recompute vals ∧ StandardInputs (IO.FP.io witnessLayout 1 recompute) vals ∧
      ∃ bounds s, (IO.FP.io witnessLayout 1 recompute).InBounds bounds vals ∧ (IO.FP.io witnessLayout 1 recompute).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessLayout 1 recompute).Inputs := fun i _ => defaultValue (IO.FP.io witnessLayout 1 recompute).inputs[i].dtype
  let s : State Ext := { mem := fun _ _ => Cell.mk .real (.fin 0)
                         regs := fun _ _ _ => none
                         pids := fun _ => 0
                         numPids := fun _ => 1
                         undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessLayout 1 recompute).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨by decide,⟨?_,?_,?_,?_,?_⟩⟩
    · intro ch ch' h; cases ch <;> cases ch' <;> simp [witnessLayout,Layout.output] at h ⊢
    · intro ch _; cases ch <;> decide
    · intro ch _; cases ch <;> decide
    · intro ch _; cases ch <;> decide
    · intro ch _ r q r' q' hr hq hr' hq' _
      change r<1 at hr; change q<1 at hq; change r'<1 at hr'; change q'<1 at hq'; omega
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 3 at i
      fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;>
        have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> change 0 < 1 <;> decide
    · intro i j _
      change Fin 3 at i
      fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;>
        have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> change 0 < 1 <;> decide
    · intro i; exact i.elim0
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.SwigluBackward.RoundedFP
