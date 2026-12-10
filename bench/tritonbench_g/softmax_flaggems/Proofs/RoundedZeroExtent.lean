import bench.tritonbench_g.softmax_flaggems.FPEquiv
import bench.tritonbench_g.softmax_flaggems.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SoftmaxFlaggemsFiniteSeed
open VeriTile.Bench.TritonBenchG.SoftmaxFlaggems HostGrid
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def d : Dimensions := ⟨1,1,0⟩
private def c : LaunchConfig := ⟨1,1,Bool.true,4⟩
private def input (backward : Bool) : (IO.FP.io backward "P" "G" "Y" d c).Inputs :=
  match backward with
  | Bool.false => Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)
  | Bool.true => Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0))
private def bound : RegionName → Nat := fun _=>0
private def state : State Ext where
  mem := fun _ _ => .mk .real (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun dt _ _=>defaultValue dt

private def plan : Plans := {
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun _=>.tree (FP.Equational.ReductionPlan.withSeed _)
  scans := FP.Equational.ReductionPlan.withSeed }
private abbrev M := FP.ScalarReduction.algebra (algebraOf nearestExactSingle plan) plan.sums

private def g : LaunchProgram := {
  clearRegisters:=Bool.true,pids:=fun _=>0,numPids:=some (fun _=>1) }

private theorem legal (backward : Bool) : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible backward "P" "G" "Y" d c (input backward) ∧
    StandardInputs (IO.FP.io backward "P" "G" "Y" d c) (input backward) ∧
    (IO.FP.io backward "P" "G" "Y" d c).InBounds bound (input backward) ∧
    (IO.FP.io backward "P" "G" "Y" d c).InputCells (input backward) state := by
  refine ⟨nearestExactSingle_admitsTable,by cases backward <;> trivial,?_,?_,?_⟩
  · intro i j _
    cases backward
    · change Fin 1 at i; fin_cases i; exact j.1.elim0
    · change Fin 2 at i; fin_cases i <;> exact j.1.elim0
  · cases backward <;> refine ⟨fun _ _=>rfl,?_,?_,?_⟩
    · intro i j _; change Fin 1 at i; fin_cases i; exact j.1.elim0
    · intro o j _; change Fin 1 at o; fin_cases o; exact j.1.elim0
    · intro i; exact i.elim0
    · intro i j _; change Fin 2 at i; fin_cases i <;> exact j.1.elim0
    · intro o j _; change Fin 1 at o; fin_cases o; exact j.1.elim0
    · intro i; exact i.elim0
  · intro i j _
    cases backward
    · change Fin 1 at i; fin_cases i; exact j.1.elim0
    · change Fin 2 at i; fin_cases i <;> exact j.1.elim0

private theorem launch_eq (backward candidate : Bool) :
    KernelLaunch.ofInvocations (sourceOf backward candidate "P" "G" "Y" d c)
      (jobs backward "P" "G" "Y" d c) = ⟨sourceOf backward candidate "P" "G" "Y" d c,[g]⟩ := by
  cases backward <;> simp [KernelLaunch.ofInvocations,jobs,Interface.forwardJobs,Interface.backwardJobs,
     FPGrid.forwardGrid,FPGrid.backwardGrid,HostGrid.grid,Interface.job,programOf,d,c,g,RealAddress.rounds]

private def code (backward variant : Bool) := (sourceOf backward variant "P" "G" "Y" d c).surfaceBody
private def setupCode (backward variant : Bool) := (code backward variant).take (if backward then 2 else 1)
private def chosen (backward variant : Bool) : List ComputeStmt :=
  match ((code backward variant)[if backward then 2 else 1]? : Option ComputeStmt) with
  | some (.ifThenElse _ yes _) => yes
  | _ => []
private def other (backward variant : Bool) : List ComputeStmt :=
  match ((code backward variant)[if backward then 2 else 1]? : Option ComputeStmt) with
  | some (.ifThenElse _ _ no) => no
  | _ => []
private theorem split_source (backward variant : Bool) : code backward variant =
    setupCode backward variant ++ [.ifThenElse (.constBool Bool.true) (chosen backward variant) (other backward variant)] := by
  cases backward <;> cases variant <;> rfl
private def setupState (backward : Bool) : State Ext :=
  let s:=(g.on (sourceOf backward Bool.false "P" "G" "Y" d c) M).initial state
  let s:=s.setReg "pid_m" .int [] (fun _=>0)
  if backward then s.setReg "m_offsets" .int [1] (fun _=>0) else s
private theorem prefix_run (backward variant : Bool) :
    run M (setupCode backward variant) ((g.on (sourceOf backward variant "P" "G" "Y" d c) M).initial state) = some (setupState backward) := by
  cases backward <;> cases variant <;>
    simp [setupCode,code,setupState,LaunchProgram.on,Invocation.initial,bindRegisters,sourceOf,
      SourcePair.forwardOriginal,SourcePair.forwardAddressCommuted,SourcePair.backwardOriginal,SourcePair.backwardAddressCommuted,
      SourcePair.program,d,c,g,state,forward_inner,AddressCandidate.forward_inner,backward_inner,AddressCandidate.backward_inner,
      softmax_kernel_innerKernel,AddressCandidate.softmax_kernel_inner_address_commutedKernel,softmax_backward_kernel_innerKernel,AddressCandidate.softmax_backward_kernel_inner_address_commutedKernel,
      ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,evalOp_unfold,numeric,bop,Region.cast,Option.bind,Fin.eq_zero,State.setReg]
  all_goals rfl
private theorem bad_prefix (backward variant : Bool) :
    ¬ Safety.traceSafeList M bound ((chosen backward variant).take (if backward then 4 else 5)) (setupState backward) := by
  cases backward <;> cases variant <;>
    simp (maxSteps := 1000000) [chosen,code,setupState,LaunchProgram.on,Invocation.initial,bindRegisters,
      sourceOf,SourcePair.forwardOriginal,SourcePair.forwardAddressCommuted,SourcePair.backwardOriginal,SourcePair.backwardAddressCommuted,
      SourcePair.program,d,c,g,state,bound,forward_inner,AddressCandidate.forward_inner,backward_inner,AddressCandidate.backward_inner,
      softmax_kernel_innerKernel,AddressCandidate.softmax_kernel_inner_address_commutedKernel,softmax_backward_kernel_innerKernel,AddressCandidate.softmax_backward_kernel_inner_address_commutedKernel,
      ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,
      step,FP.Structural.run,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,ComputeDType.eraseDType,numeric,numericLt,natLt,bop,Region.cast,
      ofFloat,toFloat,TileShape.axisDim,State.setReg,FP.ScalarReduction.algebra,algebraOf,Fin.eq_zero]

private theorem not_safe (backward variant : Bool) :
    ¬ ScheduleSafe bound (runs [(sourceOf backward variant "P" "G" "Y" d c,g)] nearestExactSingle plan) state := by
  intro h
  have hs : Safety.traceSafeList M bound (code backward variant) ((g.on (sourceOf backward variant "P" "G" "Y" d c) M).initial state) := h.1
  rw [split_source,Safety.traceSafeList_append] at hs
  have hi := hs.2 _ (prefix_run backward variant)
  rw [Safety.traceSafeList_cons] at hi
  have hb : Safety.traceSafeList M bound (chosen backward variant) (setupState backward) := by
    simpa [Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold] using hi.1
  have hp := (Safety.traceSafeList_append M bound ((chosen backward variant).take (if backward then 4 else 5))
    ((chosen backward variant).drop (if backward then 4 else 5)) (setupState backward)).mp
      (by simpa only [List.take_append_drop] using hb)
  exact bad_prefix backward variant hp.1

/-- The current public contract allows K=0 even though the chosen inner
source/grid indexes a nonempty M×N row. For both directions and both actual
sources, the unique public singleton launch is unsafe on this legal empty IO.
This is not a strong numerical inequivalence: it cannot supply safe runs. -/
theorem zero_inner_extent (backward : Bool) :
    ∃ (vals : (IO.FP.io backward "P" "G" "Y" d c).Inputs) (bounds : RegionName → Nat) (s : State Ext),
      AdmitsTable nearestExactSingle ∧ IO.FP.admissible backward "P" "G" "Y" d c vals ∧
      StandardInputs (IO.FP.io backward "P" "G" "Y" d c) vals ∧
      (IO.FP.io backward "P" "G" "Y" d c).InBounds bounds vals ∧
      (IO.FP.io backward "P" "G" "Y" d c).InputCells vals s ∧
      (∀ xs,Serialization ((original backward "P" "G" "Y" d c).launches vals) xs → ¬ ScheduleSafe bounds (runs xs nearestExactSingle plan) s) ∧
      (∀ ys,Serialization ((RoundedFP.candidate backward "P" "G" "Y" d c).launches vals) ys → ¬ ScheduleSafe bounds (runs ys nearestExactSingle plan) s) := by
  obtain ⟨ok,adm,std,inb,cells⟩:=legal backward
  refine ⟨input backward,bound,state,ok,adm,std,inb,cells,?_,?_⟩
  · intro xs hx
    rw [original,launch_eq,RoundedKernelPair.serialization_one_program] at hx
    rw [hx]
    exact not_safe backward Bool.false
  · intro ys hy
    rw [RoundedFP.candidate,launch_eq,RoundedKernelPair.serialization_one_program] at hy
    rw [hy]
    exact not_safe backward Bool.true

/-- A safety failure rules out the required full rounded Pair equivalent
judgment, but is not the user-facing strong successful-output refutation. -/
theorem zero_extent_not_pair_equivalent (backward : Bool) :
    ¬ ((original backward "P" "G" "Y" d c).pair (candidate backward "P" "G" "Y" d c)).Equivalent := by
  intro h
  obtain ⟨vals,bounds,s,ok,adm,std,inb,cells,unsafeOrig,unsafeCand⟩:=zero_inner_extent backward
  let xs:=((original backward "P" "G" "Y" d c).launches vals).flatMap fun l=>l.programs.map fun g=>(l.kernel,g)
  let ys:=((candidate backward "P" "G" "Y" d c).launches vals).flatMap fun l=>l.programs.map fun g=>(l.kernel,g)
  have hx : Serialization ((original backward "P" "G" "Y" d c).launches vals) xs := Serialization.listed _
  have hy : Serialization ((candidate backward "P" "G" "Y" d c).launches vals) ys := Serialization.listed _
  exact unsafeOrig xs hx (h nearestExactSingle ok plan vals adm std bounds inb s cells xs hx ys hy).1

#axiomsClean zero_extent_not_pair_equivalent
#axiomsClean zero_inner_extent
end
end VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.RoundedFP
