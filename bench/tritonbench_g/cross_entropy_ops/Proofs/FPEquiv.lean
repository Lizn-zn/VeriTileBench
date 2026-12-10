import bench.tritonbench_g.cross_entropy_ops.Proofs.RoundedExecution
import bench.tritonbench_g.cross_entropy_ops.Proofs.RoundedSafety
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.CrossEntropyOps.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def prog (p : Parameters) (row block : Nat) (args : RuntimeArgs.Values Ext) (back : Bool) : LaunchProgram :=
  let j := Interface.invocation Exact.back p args back row block
  programOf j j.arguments

specification equivalenceForward (p : Parameters) (row block : Nat) (args : RuntimeArgs.Values Ext) (R : Rules) :
    originalForward p row block args ≡[R] candidateForward p row block args := by
  apply RoundedKernelPair.of_one_program R.assumptions (originalForward p row block args) (candidateForward p row block args) rfl
    (gp:=prog p row block args Bool.false) (gq:=prog p row block args Bool.false) rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  obtain ⟨positive,separate,outputs,outputsZ,lossZ⟩ := dom.1 rfl
  let start := (Interface.invocation M p args Bool.false row block).initial initial
  have abi : RuntimeArgs.Bound p start args := Interface.invocation_abi M p args Bool.false row block initial
  have safe : TraceSafe M bounds (forwardSyntax p) start := by
    apply Actual.forward_safe M p start positive separate args abi bounds
    · exact bounded.2.1 (1 : Fin 2) PUnit.unit trivial
    · intro lane active
      exact bounded.2.1 (0 : Fin 2) (⟨block*p.block+lane.val,active⟩,()) trivial
    · intro owns
      have lower : (0 : Int)≤(block : Int)*p.block := mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
      have upper := lt_of_lt_of_le owns.2 (min_le_left _ _)
      have nonneg : 0≤KernelNative.target p start-p.classStart := le_trans lower owns.1
      have hk : (KernelNative.target p start-p.classStart).toNat<p.cols := by
        exact_mod_cast (show ((KernelNative.target p start-p.classStart).toNat : Int)<p.cols by
          simpa [Int.toNat_of_nonneg nonneg] using upper)
      exact bounded.2.1 (0 : Fin 2) (⟨_,hk⟩,()) trivial
    · exact bounded.2.2.1 (0 : Fin 3) () (Or.inl (by simp))
    · exact bounded.2.2.1 (1 : Fin 3) () (Or.inl (by simp))
    · intro sp; exact bounded.2.2.1 (2 : Fin 3) () (Or.inr sp)
  obtain ⟨final,ran,lse,loss,zloss,mem⟩ := Actual.forward_executes M p start positive separate args abi
  have frame : (IO.FP.io Bool.false p row block args).Frame vals initial final := by
    intro r o outside
    have hm := outside.1 (1 : Fin 3) () (Or.inl (by simp))
    have hl := outside.1 (0 : Fin 3) () (Or.inl (by simp))
    rw [mem]
    cases sp : p.split
    · have hz := outside.1 (2 : Fin 3) () (Or.inr sp)
      simp only [sp,Bool.false_eq_true,if_false,State.write]
      change (if r=p.zloss ∧ o=p.zlossBase+block*p.rows+row then zloss else
        if r=p.loss ∧ o=p.lossBase+block*p.rows+row then loss else
        if r=p.lse ∧ o=p.lseBase+block*p.rows+row then lse else initial.mem r o)=_
      rw [if_neg (by tauto),if_neg (by tauto),if_neg (by tauto)]
    · simp only [sp,if_true,State.write]
      change (if r=p.loss ∧ o=p.lossBase+block*p.rows+row then loss else
        if r=p.lse ∧ o=p.lseBase+block*p.rows+row then lse else initial.mem r o)=_
      rw [if_neg (by tauto),if_neg (by tauto)]
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(prog p row block args Bool.false).on (forwardSyntax p) M] initial
    rwa [scheduleSafe_singleton]
  · change ScheduleSafe bounds [(prog p row block args Bool.false).on (forwardIndexCommutedSyntax p) M] initial
    rw [scheduleSafe_singleton]
    exact (SourcePair.same_safe M bounds Bool.false p start).mp safe
  · change runSchedule [(prog p row block args Bool.false).on (forwardSyntax p) M] initial=some final
    rwa [runSchedule_singleton]
  · change runSchedule [(prog p row block args Bool.false).on (forwardIndexCommutedSyntax p) M] initial=some final
    rw [runSchedule_singleton]
    exact (SourcePair.same_run M Bool.false p start).symm.trans ran
  · intro o j active; rfl

specification equivalenceBackward (p : Parameters) (row block : Nat) (args : RuntimeArgs.Values Ext) (R : Rules) :
    originalBackward p row block args ≡[R] candidateBackward p row block args := by
  apply RoundedKernelPair.of_one_program R.assumptions (originalBackward p row block args) (candidateBackward p row block args) rfl
    (gp:=prog p row block args Bool.true) (gq:=prog p row block args Bool.true) rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  let start := (Interface.invocation M p args Bool.true row block).initial initial
  have abi : RuntimeArgs.Bound p start args := Interface.invocation_abi M p args Bool.true row block initial
  have binding : (Interface.Backward.programIO M p args row block).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have safe : TraceSafe M bounds (backwardSyntax p) start := by
    apply Actual.backward_safe M p start args abi bounds
    · exact bounded.2.1 (1 : Fin 4) PUnit.unit trivial
    · intro active
      exact bounded.2.1 (3 : Fin 4) PUnit.unit trivial
    · intro lane active
      exact bounded.2.1 (0 : Fin 4) (⟨block*p.block+lane.val,active⟩,()) trivial
    · exact bounded.2.1 (2 : Fin 4) PUnit.unit trivial
    · intro lane active
      exact bounded.2.2.1 (0 : Fin 1) (lane,()) active
  obtain ⟨final,ran,mem⟩ := Actual.backward_executes M p start args abi
  have frame : (IO.FP.io Bool.true p row block args).Frame vals initial final := by
    intro r o outside
    apply mem
    intro lane active
    exact outside.1 (0 : Fin 1) (lane,()) active
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(prog p row block args Bool.true).on (backwardSyntax p) M] initial
    rwa [scheduleSafe_singleton]
  · change ScheduleSafe bounds [(prog p row block args Bool.true).on (backwardIndexCommutedSyntax p) M] initial
    rw [scheduleSafe_singleton]
    exact (SourcePair.same_safe M bounds Bool.true p start).mp safe
  · change runSchedule [(prog p row block args Bool.true).on (backwardSyntax p) M] initial=some final
    rwa [runSchedule_singleton]
  · change runSchedule [(prog p row block args Bool.true).on (backwardIndexCommutedSyntax p) M] initial=some final
    rw [runSchedule_singleton]
    exact (SourcePair.same_run M Bool.true p start).symm.trans ran
  · intro o j active; rfl

private def witnessParameters : Parameters :=
  { zloss:="zloss",logitScale:=1,loss:="loss",lse:="lse",logits:="logits",gradient:="gradient",upstream:="upstream",labels:=⟨"labels"⟩
    rows:=1,cols:=1,totalClasses:=1,classStart:=0,ignored:= -100,logitsStride:=1,gradientStride:=1,
    upstreamStride:=1,block:=1,smoothing:=0,squareScale:=0,hasSmoothing:=Bool.false,split:=Bool.false }
private def witnessArgs : RuntimeArgs.Values Ext := ⟨⟨.fin 0,.fin 0⟩,.fin 1⟩

theorem legal_inputs_forward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Bool.false witnessParameters 0 0 witnessArgs).Inputs,
      IO.FP.admissible Bool.false witnessParameters 0 0 witnessArgs vals ∧ StandardInputs (IO.FP.io Bool.false witnessParameters 0 0 witnessArgs) vals ∧
      ∃ bounds s, (IO.FP.io Bool.false witnessParameters 0 0 witnessArgs).InBounds bounds vals ∧
        (IO.FP.io Bool.false witnessParameters 0 0 witnessArgs).InputCells vals s := by
  let io := IO.FP.io Bool.false witnessParameters 0 0 witnessArgs
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _=>if r="labels" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro _; exact ⟨by decide,by decide,by decide,by decide,by decide⟩
  · intro i j active; change Fin 2 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      · change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change PUnit at j; cases j; decide
    · intro i j active; change Fin 3 at i; fin_cases i
      all_goals change PUnit at j; cases j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl

theorem legal_inputs_backward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Bool.true witnessParameters 0 0 witnessArgs).Inputs,
      IO.FP.admissible Bool.true witnessParameters 0 0 witnessArgs vals ∧ StandardInputs (IO.FP.io Bool.true witnessParameters 0 0 witnessArgs) vals ∧
      ∃ bounds s, (IO.FP.io Bool.true witnessParameters 0 0 witnessArgs).InBounds bounds vals ∧
        (IO.FP.io Bool.true witnessParameters 0 0 witnessArgs).InputCells vals s := by
  let io := IO.FP.io Bool.true witnessParameters 0 0 witnessArgs
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _=>if r="labels" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro h; cases h
  · intro i j active; change Fin 4 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 4 at i; fin_cases i
      · change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change PUnit at j; cases j; decide
      · change PUnit at j; cases j; decide
      · change PUnit at j; cases j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 4 at i; fin_cases i <;> rfl
#axiomsClean equivalenceForward
#axiomsClean equivalenceBackward
#axiomsClean legal_inputs_forward
#axiomsClean legal_inputs_backward
end
end VeriTile.Bench.Repairs.CrossEntropyOps.RoundedFP
