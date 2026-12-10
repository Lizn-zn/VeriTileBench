import bench.tritonbench_g.index_select_cat.FPEquiv
import bench.tritonbench_g.index_select_cat.Proofs.LegacyFPEquiv
import bench.tritonbench_g.index_select_cat.Proofs.LogicalIO
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
import bench.tritonbench_g.kcache_copy_triton.Proofs.Sources.Mathematical_TypedCopy

namespace VeriTile.Bench.Repairs.IndexSelectCat.Actual
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

open TypedGather (indexOffset column row inputOffset outputOffset active)

def loaded {α : Type} [Inhabited α] (M : Algebra α) (p : Layout) (s : State α)
    (i : TileIndex [p.BI,p.BC]) : Cell α :=
  .mk .real (M.fp32Load ((s.mem p.source (inputOffset p s i)).read .real))

def copied {α : Type} [Inhabited α] (M : Algebra α) (p : Layout) (s : State α) : State α :=
  (TileShape.allIndices [p.BI,p.BC]).foldl
    (fun t i => if active p s i then t.write p.output (outputOffset p s i) (loaded M p s i)
      else t) s

/-- Every original typed source statement executes for an arbitrary raw payload
carrier, arbitrary initial registers, and arbitrary unused numeric callbacks. -/
@[irreducible] def execution {α : Type} [Inhabited α] (M : Algebra α)
    (p : Layout) (s : State α) :
    {t : State α // FP.Structural.exec M (index_select_cat_fwd_kernel_repairedKernel p) s = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [index_select_cat_fwd_kernel_repairedKernel,
    ComputeKernel.surfaceBody,FP.Structural.exec,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
    Option.bind,natLt,numericLt,ComputeDType.eraseDType,numeric,bop,
    ofFloat,toFloat,Region.cast,FP.Structural.store,TileShape.dropInsertedIndex,
    -Nat.cast_mul, -Nat.cast_add, ←Int.natCast_mul, ←Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt]
  rfl

theorem execution_memory {α : Type} [Inhabited α] (M : Algebra α)
    (p : Layout) (s : State α) :
    (execution M p s).val.mem=(copied M p s).mem := by
  simp (config := { contextual := Bool.true }) [execution,copied,masked_scatter_memory,
    loaded,active,inputOffset,outputOffset,row,indexOffset,column,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,Int.natCast_mul,Int.natCast_add]

theorem frame {α : Type} [Inhabited α] (M : Algebra α)
    (p : Layout) (s : State α) (r : RegionName) (o : Nat)
    (hmiss : r ≠ p.output ∨ ∀ i, active p s i → o ≠ outputOffset p s i) :
    (execution M p s).val.mem r o=s.mem r o := by
  rw [execution_memory]
  unfold copied
  apply State.masked_scatter_frame
  exact hmiss.imp id (fun h i _ hi => h i hi)

theorem trace {α : Type} [Inhabited α] (M : Algebra α) (p : Layout)
    (bounds : RegionName → Nat) (s : State α)
    (indices : ∀ i : Fin p.BI, s.pids 0 * p.BI + i.val < p.rows →
      s.pids 0 * p.BI + i.val < bounds p.index)
    (inputs : ∀ i, TypedGather.active p s i → TypedGather.inputOffset p s i < bounds p.source)
    (outputs : ∀ i, TypedGather.active p s i → TypedGather.outputOffset p s i < bounds p.output) :
    FP.Structural.TraceSafe M bounds (index_select_cat_fwd_kernel_repairedKernel p) s := by
  simp (config := { maxSteps := 500000 }) [FP.Structural.TraceSafe, index_select_cat_fwd_kernel_repairedKernel,
    ComputeKernel.surfaceBody, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
    Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold,
    Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
    Safety.maskActive_unfold, step, evalExpr, evalComputeOp, evalOp_unfold,
    evalOffsets, evalDeltas, Option.bind, natLt, numericLt, ComputeDType.eraseDType,
    numeric, bop, ofFloat, toFloat, Region.cast, FP.Structural.store,
    State.setReg, -Nat.cast_mul, -Nat.cast_add, ←Int.natCast_mul, ←Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt, TileShape.dropInsertedIndex, Broadcast.leftIndex, Broadcast.rightIndex]
  refine ⟨indices, ?_, ?_⟩
  · intro i j hi hj
    simpa [TypedGather.inputOffset, TypedGather.row, TypedGather.indexOffset,
      TypedGather.column, hi, Int.natCast_mul, Int.natCast_add] using inputs (i, j, ()) ⟨hi, hj⟩
  · intro i j hi hj
    exact outputs (i, j, ()) ⟨hi, hj⟩

theorem candidate_trace {α : Type} [Inhabited α] (M : Algebra α) (p : Layout)
    (bounds : RegionName → Nat) (s : State α)
    (indices : ∀ i : Fin p.BI, s.pids 0 * p.BI + i.val < p.rows →
      s.pids 0 * p.BI + i.val < bounds p.index)
    (inputs : ∀ i, TypedGather.active p s i → TypedGather.inputOffset p s i < bounds p.source)
    (outputs : ∀ i, TypedGather.active p s i → TypedGather.outputOffset p s i < bounds p.output) :
    FP.Structural.TraceSafe M bounds (index_select_cat_fwd_kernel_index_commutedKernel p) s := by
  simp (config := { maxSteps := 500000 }) [FP.Structural.TraceSafe, index_select_cat_fwd_kernel_index_commutedKernel,
    ComputeKernel.surfaceBody, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
    Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold,
    Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
    Safety.maskActive_unfold, step, evalExpr, evalComputeOp, evalOp_unfold,
    evalOffsets, evalDeltas, Option.bind, natLt, numericLt, ComputeDType.eraseDType,
    numeric, bop, ofFloat, toFloat, Region.cast, FP.Structural.store,
    State.setReg, -Nat.cast_mul, -Nat.cast_add, ←Int.natCast_mul, ←Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt, Int.mul_comm (p.BI : Int) (s.pids 0 : Int), TileShape.dropInsertedIndex, Broadcast.leftIndex, Broadcast.rightIndex]
  refine ⟨indices, ?_, ?_⟩
  · intro i j hi hj
    simpa [TypedGather.inputOffset, TypedGather.row, TypedGather.indexOffset,
      TypedGather.column, hi, Int.natCast_mul, Int.natCast_add] using inputs (i, j, ()) ⟨hi, hj⟩
  · intro i j hi hj
    exact outputs (i, j, ()) ⟨hi, hj⟩

#axiomsClean trace
#axiomsClean candidate_trace
#axiomsClean execution
#axiomsClean execution_memory
#axiomsClean frame
end
end VeriTile.Bench.Repairs.IndexSelectCat.Actual

namespace VeriTile.Bench.Repairs.IndexSelectCat.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000

private def program (rowPid colPid : Nat) : LaunchProgram :=
  { pids:=fun ax=>if ax=0 then rowPid else if ax=1 then colPid else 0 }

specification equivalence (p : Layout) (rowPid colPid : Nat) (R : Rules) :
    original p rowPid colPid ≡[R] candidate p rowPid colPid := by
  apply RoundedKernelPair.of_one_program R.assumptions (original p rowPid colPid) (candidate p rowPid colPid) rfl
    (gp:=program rowPid colPid) (gq:=program rowPid colPid) rfl rfl
  intro M allowed vals dom bounds inb initial cells
  let k := index_select_cat_fwd_kernel_repairedKernel p
  let c := index_select_cat_fwd_kernel_index_commutedKernel p
  let s := ((program rowPid colPid).on k M).initial initial
  let f := Actual.execution M p s
  have binding := ProgramIO.InputCells.toInputBinding cells
  have metadata : ∀ i, LogicalIO.index p rowPid i<p.rows →
      (initial.mem p.index (LogicalIO.index p rowPid i)).read .int=vals (0 : Fin 2) (i,()) :=
    fun i a=>binding (0 : Fin 2) (i,()) a
  have act (i) : TypedGather.active p s i ↔ LogicalIO.Active p rowPid colPid i := by
    rfl
  have off (i) : TypedGather.outputOffset p s i=LogicalIO.write p rowPid colPid i := rfl
  have idx : ∀ i : Fin p.BI,s.pids 0*p.BI+i.val<p.rows → s.pids 0*p.BI+i.val<bounds p.index :=
    fun i a=>inb.2.1 (0 : Fin 2) (i,()) a
  have inp : ∀ i,TypedGather.active p s i → TypedGather.inputOffset p s i<bounds p.source := by
    intro i active
    change TypedGather.inputOffset p (LogicalIO.initial rowPid colPid initial) i<bounds p.source
    rw [LogicalIO.input_offset p rowPid colPid (fun i=>vals (0 : Fin 2) (i,())) initial metadata i ((act i).mp active)]
    exact inb.2.1 (1 : Fin 2) i ((act i).mp active)
  have out : ∀ i,TypedGather.active p s i → TypedGather.outputOffset p s i<bounds p.output :=
    fun i a=>inb.2.2.1 (0 : Fin 1) i ((act i).mp a)
  have frame : (IO.FP.io p rowPid colPid).Frame vals initial f.val := by
    intro r o outside
    apply Actual.frame M p s
    by_cases reg : r≠p.output
    · exact Or.inl reg
    · right; intro i a
      exact (outside.1 (0 : Fin 1) i ((act i).mp a)).resolve_left reg
  refine ⟨?_,?_,f.val,f.val,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(program rowPid colPid).on k M] initial
    rw [scheduleSafe_singleton]; exact Actual.trace M p bounds s idx inp out
  · change ScheduleSafe bounds [(program rowPid colPid).on c M] initial
    rw [scheduleSafe_singleton]; exact Actual.candidate_trace M p bounds s idx inp out
  · change runSchedule [(program rowPid colPid).on k M] initial=some f.val
    rw [runSchedule_singleton]; exact f.property
  · change runSchedule [(program rowPid colPid).on c M] initial=some f.val
    rw [runSchedule_singleton]; exact (Rewrite.execution_eq M p s).symm.trans f.property
  · intro o j active; rfl

private def witnessLayout : Layout := ⟨"out","x","index",1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessLayout 0 0).Inputs,
      IO.FP.admissible witnessLayout 0 0 vals ∧ StandardInputs (IO.FP.io witnessLayout 0 0) vals ∧
      ∃ bounds s, (IO.FP.io witnessLayout 0 0).InBounds bounds vals ∧
        (IO.FP.io witnessLayout 0 0).InputCells vals s := by
  let io := IO.FP.io witnessLayout 0 0
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext := {mem:=fun r _=>if r="index" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
                        regs:=fun _ _ _=>none
                        pids:=fun _=>0
                        numPids:=fun _=>1
                        undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro a b _ _ _; exact @Subsingleton.elim (Fin 1 × Fin 1 × PUnit) inferInstance a b
  · intro i j active; change Fin 2 at i; fin_cases i
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      · change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.IndexSelectCat.RoundedFP
