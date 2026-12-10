import bench.tritonbench_g.layer_norm_ops.FPEquiv
import bench.tritonbench_g.layer_norm_ops.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.LayerNormOps.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

specification equivalenceForward (p : ForwardParameters) (pid : Nat) (R : Rules) :
    originalForward p pid ≡[R] candidateForward p pid := by
  apply RoundedKernelPair.of_one_program R.assumptions (originalForward p pid) (candidateForward p pid) rfl rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  have admissible := dom.1
  change (Interface.forwardIO M p pid).InBounds bounds vals at bounded
  have binding : (Interface.forwardIO M p pid).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  obtain ⟨safe,final,ran,values,frame⟩ :=
    Interface.forward_implements M p pid admissible vals trivial bounds bounded initial binding
  have sameMem : ((Interface.invocation M (forwardKernel p) pid).run initial).map State.mem =
      ((Interface.invocation M (forwardMaskReusedKernel p) pid).run initial).map State.mem := by
    exact SourcePair.forward_memory M p _
  have originalRan : (Interface.invocation M (forwardKernel p) pid).run initial=some final := by
    exact (runSchedule_singleton _ _).symm.trans ran
  rw [originalRan] at sameMem
  cases hc : (Interface.invocation M (forwardMaskReusedKernel p) pid).run initial with
  | none => simp [hc] at sameMem
  | some candidate =>
    have memory : final.mem=candidate.mem := by simpa [hc] using sameMem
    refine ⟨safe,?_,final,candidate,ran,?_,?_,frame,?_⟩
    · change ScheduleSafe bounds [Interface.invocation M (forwardMaskReusedKernel p) pid] initial
      rw [scheduleSafe_singleton]
      change TraceSafe M bounds (forwardMaskReusedKernel p)
        ((Interface.invocation M (forwardMaskReusedKernel p) pid).initial initial)
      apply SourcePair.forward_candidate_safe
      · intro j hj
        exact bounded.2.1 ⟨0,by simp [Interface.forwardIO,Interface.forwardInputs]⟩ (j,()) hj
      · intro j hj
        exact bounded.2.1 ⟨1,by simp [Interface.forwardIO,Interface.forwardInputs]⟩ (j,()) hj
      · intro h j hj
        exact bounded.2.1 ⟨2,by simp [Interface.forwardIO,Interface.forwardInputs]⟩ (j,()) ⟨h,hj⟩
      · intro h j hj
        exact bounded.2.1 ⟨3,by simp [Interface.forwardIO,Interface.forwardInputs]⟩ (j,()) ⟨h,hj⟩
      · intro j hj
        exact bounded.2.2.1 ⟨0,by simp [Interface.forwardIO,Interface.forwardOutputs]⟩ (j,()) hj
      · intro h j hj
        exact bounded.2.2.1 ⟨1,by simp [Interface.forwardIO,Interface.forwardOutputs]⟩ (j,()) ⟨h,hj⟩
      · intro h
        exact bounded.2.2.1 ⟨2,by simp [Interface.forwardIO,Interface.forwardOutputs]⟩ () h
      · exact bounded.2.2.1 ⟨3,by simp [Interface.forwardIO,Interface.forwardOutputs]⟩ () trivial
    · change runSchedule [Interface.invocation M (forwardMaskReusedKernel p) pid] initial=some candidate
      rw [runSchedule_singleton,hc]
    · intro o j _
      change mapCell id (final.mem _ _) = mapCell id (candidate.mem _ _)
      rw [memory]
    · change (Interface.forwardIO M p pid).Frame vals initial candidate
      unfold ProgramIO.Frame at frame ⊢
      simpa only [←memory] using frame


specification equivalenceBackward (p : BackwardParameters) (pid : Nat) (R : Rules) :
    originalBackward p pid ≡[R] candidateBackward p pid := by
  apply RoundedKernelPair.of_one_program R.assumptions (originalBackward p pid) (candidateBackward p pid) rfl rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  have admissible := dom.1
  have binding : (Interface.backwardIO M p pid).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  obtain ⟨safe,final,ran,values,frame⟩ :=
    Interface.backward_implements M p pid admissible vals trivial bounds bounded initial binding
  have sameRun : (Interface.invocation M (backwardKernel p) pid).run initial =
      (Interface.invocation M (backwardRowStartReusedKernel p) pid).run initial := by
    exact SourcePair.backward_run M p _
  have sameSafe : (Interface.invocation M (backwardKernel p) pid).Safe bounds initial ↔
      (Interface.invocation M (backwardRowStartReusedKernel p) pid).Safe bounds initial := by
    exact SourcePair.backward_safe M bounds p _
  refine ⟨safe,?_,final,final,ran,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [Interface.invocation M (backwardRowStartReusedKernel p) pid] initial
    rw [scheduleSafe_singleton]
    exact sameSafe.mp ((scheduleSafe_singleton _ _ _).mp safe)
  · change runSchedule [Interface.invocation M (backwardRowStartReusedKernel p) pid] initial=some final
    rw [runSchedule_singleton,←sameRun]
    exact (runSchedule_singleton _ _).symm.trans ran
  · intro o j _
    rfl


private def witnessForward : ForwardParameters where
  x := "x"
  y := "y"
  weight := "weight"
  bias := "bias"
  residual := "residual"
  residualOut := "residualOut"
  mean := "mean"
  rstd := "rstd"
  xStride := 1
  yStride := 1
  residualStride := 1
  residualOutStride := 1
  columns := 1
  block := 1
  epsilon := 1
  rms := Bool.false
  hasResidual := Bool.false
  storeResidual := Bool.false
  hasBias := Bool.false

private def witnessBackward : BackwardParameters where
  x := "x"
  weight := "weight"
  bias := "bias"
  y := "y"
  dy := "dy"
  dx := "dx"
  dw := "dw"
  db := "db"
  dres := "dres"
  dresIn := "dresIn"
  mean := "mean"
  rstd := "rstd"
  xStride := 1
  yStride := 1
  dyStride := 1
  dxStride := 1
  dresStride := 1
  dresInStride := 1
  meanStride := 1
  rstdStride := 1
  rows := 1
  columns := 1
  rowsPerProgram := 1
  block := 1
  epsilon := 1
  rms := Bool.false
  hasDres := Bool.false
  storeDres := Bool.false
  hasBias := Bool.false
  recompute := Bool.false

private theorem forward_witness_admissible : KernelExecution.ForwardAdmissible witnessForward := by
  constructor <;> decide

private theorem backward_witness_admissible : KernelReadback.Admissible witnessBackward := by
  constructor
  · intro r hr
    simp [KernelInvariant.reads, witnessBackward] at hr
    rcases hr with h | h | h | h | h <;> subst r <;> simp [Backward.RegionOutside, witnessBackward]
  · constructor <;> decide
  · decide
  · decide
  · decide

private def witnessState : State Ext :=
  { mem := fun _ _ => Cell.mk .fp32 (.fin 0)
    regs := fun _ _ _ => none
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => defaultValue d }

theorem legal_inputsForward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (.forward witnessForward) 0).Inputs,
      IO.FP.admissible (.forward witnessForward) 0 vals ∧ StandardInputs (IO.FP.io (.forward witnessForward) 0) vals ∧
      ∃ bounds s, (IO.FP.io (.forward witnessForward) 0).InBounds bounds vals ∧
        (IO.FP.io (.forward witnessForward) 0).InputCells vals s := by
  classical
  let vals : (IO.FP.io (.forward witnessForward) 0).Inputs := fun i _ => defaultValue (IO.FP.io (.forward witnessForward) 0).inputs[i].dtype
  let bounds (r : RegionName) := if r ∈ (IO.FP.io (.forward witnessForward) 0).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,forward_witness_admissible,?_,bounds,witnessState,?_,?_⟩
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 4 at i
      fin_cases i <;>
        simp [IO.FP.io, windows, Interface.forwardIO, Interface.forwardRead,
          Interface.forwardInputs, witnessForward, bounds]
      all_goals first | exact j.1.isLt | (have h₁ := j.1.isLt; have h₂ := j.2.1.isLt; omega)
    · intro o j _
      change Fin 4 at o
      fin_cases o <;>
        simp [IO.FP.io, windows, Interface.forwardIO, Interface.forwardWrite,
          Interface.forwardOutputs, witnessForward, bounds]
      all_goals first | exact j.1.isLt | (have h₁ := j.1.isLt; have h₂ := j.2.1.isLt; omega)
    · intro i; exact i.elim0
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputsForward

theorem legal_inputsBackward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (.backward witnessBackward) 0).Inputs,
      IO.FP.admissible (.backward witnessBackward) 0 vals ∧ StandardInputs (IO.FP.io (.backward witnessBackward) 0) vals ∧
      ∃ bounds s, (IO.FP.io (.backward witnessBackward) 0).InBounds bounds vals ∧
        (IO.FP.io (.backward witnessBackward) 0).InputCells vals s := by
  classical
  let vals : (IO.FP.io (.backward witnessBackward) 0).Inputs := fun i _ => defaultValue (IO.FP.io (.backward witnessBackward) 0).inputs[i].dtype
  let bounds (r : RegionName) := if r ∈ (IO.FP.io (.backward witnessBackward) 0).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,backward_witness_admissible,?_,bounds,witnessState,?_,?_⟩
  · intro i j _
    change Fin 7 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 7 at i
      fin_cases i <;>
        simp [IO.FP.io, windows, Interface.backwardIO, Interface.backwardRead,
          Interface.backwardInputs, witnessBackward, bounds]
      all_goals first | exact j.1.isLt | (have h₁ := j.1.isLt; have h₂ := j.2.1.isLt; omega)
    · intro o j _
      change Fin 5 at o
      fin_cases o <;>
        simp [IO.FP.io, windows, Interface.backwardIO, Interface.backwardWrite,
          Interface.backwardOutputs, witnessBackward, bounds]
      all_goals first | exact j.1.isLt | (have h₁ := j.1.isLt; have h₂ := j.2.1.isLt; omega)
    · intro i; exact i.elim0
  · intro i j _
    change Fin 7 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputsBackward

#axiomsClean equivalenceForward
#axiomsClean equivalenceBackward
end
end VeriTile.Bench.Repairs.LayerNormOps.RoundedFP
