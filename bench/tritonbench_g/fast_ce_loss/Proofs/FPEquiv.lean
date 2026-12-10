import bench.tritonbench_g.fast_ce_loss.Proofs.PublicZero
import bench.tritonbench_g.fast_ce_loss.Proofs.ConditionalChunked
import bench.tritonbench_g.fast_ce_loss.Proofs.ConditionalForward
import bench.tritonbench_g.fast_ce_loss.Proofs.ZeroInputs
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedBackward
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedPair
import bench.tritonbench_g.fast_ce_loss.Proofs.IOBinding
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

/-! The authoritative public backward conclusion, not a replacement local objective. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelExecution PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 25000

private def backwardProgram (p : Parameters) (row chunk : Nat) : LaunchProgram :=
  programOf (PublicIO.backwardInvocation Exact.back p row chunk)

specification equivalenceBackward (p : Parameters) (row chunk : Nat) (R : Rules) :
    originalBackward p row chunk ≡[R] candidateBackward p row chunk := by
  apply RoundedKernelPair.of_one_program R.assumptions
    (originalBackward p row chunk) (candidateBackward p row chunk) rfl
    (gp:=backwardProgram p row chunk) (gq:=backwardProgram p row chunk) rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  let start := ((backwardProgram p row chunk).on (KernelSource.backward p) M).initial initial
  have hbound : (PublicIO.backwardIO Exact.back id id p row chunk Bool.true).InBounds bounds vals := bounded
  have hbinding : (PublicIO.backwardIO Exact.back id id p row chunk Bool.true).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have ht : KernelSource.label p start=backwardLabel p Bool.true vals :=
    PublicIO.backward_label Exact.back p row chunk Bool.true vals initial hbinding
  have safe : TraceSafe M bounds (KernelSource.backward p) start := by
    apply ActualBackward.backward_safe M bounds p start
    · exact bounded.2.1 (0:Fin 4) PUnit.unit trivial
    · intro lane active
      exact PublicIO.backward_tile_bounds Exact.back p row chunk Bool.true vals bounds hbound lane active
    · intro active
      exact bounded.2.1 (3:Fin 4) PUnit.unit (by rwa [ht] at active)
    · exact bounded.2.1 (2:Fin 4) PUnit.unit trivial
  obtain ⟨final,ran,oldFrame⟩ := ActualBackward.backward_complete M p start
  have frame : (IO.FP.io p (.backward row chunk)).Frame vals initial final := by
    intro r o outside
    exact oldFrame r o (fun lane active => outside.1 (0:Fin 1) (lane,PUnit.unit) active)
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(backwardProgram p row chunk).on (KernelSource.backward p) M] initial
    rw [scheduleSafe_singleton]; exact safe
  · change ScheduleSafe bounds [(backwardProgram p row chunk).on (SourceEquivalence.backwardProgram Bool.true p).kernel M] initial
    rw [scheduleSafe_singleton]; exact ((ActualPair.backward_congr M p start).2 bounds).mp safe
  · change runSchedule [(backwardProgram p row chunk).on (KernelSource.backward p) M] initial=some final
    rw [runSchedule_singleton]; exact ran
  · change runSchedule [(backwardProgram p row chunk).on (SourceEquivalence.backwardProgram Bool.true p).kernel M] initial=some final
    rw [runSchedule_singleton]; exact (ActualPair.backward_congr M p start).1.symm.trans ran
  · intro o j active; rfl

private def testParameters : Parameters := ⟨"Logits",⟨"Labels"⟩,"Loss","LSE","Upstream",1,1,1,1,1,1,0,1,Bool.false,Bool.false⟩

theorem legal_inputs_backward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io testParameters (.backward 0 0)).Inputs,
      IO.FP.admissible testParameters (.backward 0 0) vals ∧ StandardInputs (IO.FP.io testParameters (.backward 0 0)) vals ∧
      ∃ bounds s,(IO.FP.io testParameters (.backward 0 0)).InBounds bounds vals ∧
        (IO.FP.io testParameters (.backward 0 0)).InputCells vals s := by
  let io := IO.FP.io testParameters (.backward 0 0)
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>(0:Int)
    | ⟨1,_⟩ => fun _=>Ext.fin 0
    | ⟨2,_⟩ => fun _=>Ext.fin 0
    | ⟨3,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun r _=>if r="Labels" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 4 at i; fin_cases i
    · trivial
    all_goals exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 4 at i; fin_cases i
      · change PUnit at j; have eq : j=() := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j
        have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change PUnit at j; have eq : j=() := Subsingleton.elim _ _; subst j; decide
      · change PUnit at j; have eq : j=() := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 4 at i; fin_cases i <;> rfl

#axiomsClean legal_inputs_backward
#axiomsClean equivalenceBackward
end
end VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
