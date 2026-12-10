import Mathlib.Tactic.FinCases
import bench.tritonbench_g.index_select_bwd.FPEquiv
import bench.tritonbench_g.index_select_bwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
import bench.tritonbench_g.vector_addition.Proofs.Mathematical_TypedFloat

namespace VeriTile.Bench.Repairs.IndexSelectBwd.ActualSource
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs (masked_scatter_memory)
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

/-- Both widths execute the same actual rounded load/cast/add graph. -/
def scalar {α : Type} (M : Algebra α) (x y : α) : α :=
  M.binary (some .fp32) .real .add
    (M.cast (some .fp32) .real .real (M.fp32Load x))
    (M.cast (some .fp32) .real .real (M.fp32Load y))

def expected {α : Type} [Inhabited α] (M : Algebra α) (p : Launch) (s : State α) :=
  (TileShape.allIndices [p.block]).foldl (fun mem i =>
    if i.1.val<p.count then fun r o =>
      if r=p.destination ∧ o=i.1.val*p.stride then
        Cell.mk .real (scalar M
          ((s.mem p.destination (i.1.val*p.stride)).read .real)
          ((s.mem p.incoming i.1.val).read .real))
      else mem r o
    else mem) s.mem

/-- Constructed complete typed execution, not an assumed launch result. -/
def execution {α : Type} [Inhabited α] (M : Algebra α) (p : Launch) (s : State α) :
    {t : State α // FP.Structural.exec M (index_select_cat_bwd_repaired_kernel p) s=some t} := by
  rcases p with ⟨dst,inp,count,stride,block⟩
  refine ⟨?_,?_⟩
  swap
  simp [index_select_cat_bwd_repaired_kernel,FP.Structural.exec,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
    Option.bind,numericLt,natLt,bop,numeric,store,Region.cast,
    ComputeDType.eraseDType,ofFloat,toFloat]
  rfl

theorem execution_memory {α : Type} [Inhabited α] (M : Algebra α) (p : Launch) (s : State α) :
    (execution M p s).val.mem=expected M p s := by
  rcases p with ⟨dst,inp,count,stride,block⟩
  simp [execution,expected,scalar,bop,Broadcast.leftIndex,Broadcast.rightIndex,
    masked_scatter_memory,State.setReg]
  congr 1
  funext mem i
  by_cases h : i.1.val<count
  · simp [h,Int.ofNat_lt,Int.toNat_mul]
  · simp [h,Int.ofNat_lt]

theorem expected_scatter {α : Type} [Inhabited α] (M : Algebra α) (p : Launch) (s : State α) :
    expected M p s = ((TileShape.allIndices [p.block]).foldl (fun state i =>
      if i.1.val<p.count then state.write p.destination (i.1.val*p.stride)
        (Cell.mk .real (scalar M ((s.mem p.destination (i.1.val*p.stride)).read .real)
          ((s.mem p.incoming i.1.val).read .real))) else state) s).mem := by
  rw [masked_scatter_memory]
  rfl

theorem readback {α : Type} [Inhabited α] (M : Algebra α) (p : Launch) (s : State α)
    (unitStride : p.stride=1) (i : TileIndex [p.block]) (active : i.1.val<p.count) :
    (execution M p s).val.mem p.destination i.1.val =
      Cell.mk .real (scalar M ((s.mem p.destination i.1.val).read .real)
        ((s.mem p.incoming i.1.val).read .real)) := by
  rw [execution_memory,expected_scatter]
  have injective : Function.Injective (fun i : TileIndex [p.block] => i.1.val*p.stride) := by
    intro a b eq
    simp only [unitStride,Nat.mul_one] at eq
    exact Prod.ext (Fin.ext eq) (Subsingleton.elim _ _)
  simpa only [unitStride,Nat.mul_one] using State.masked_scatter_readback p.destination
    (fun i : TileIndex [p.block] => i.1.val*p.stride)
    (fun i => Cell.mk .real (scalar M ((s.mem p.destination (i.1.val*p.stride)).read .real)
      ((s.mem p.incoming i.1.val).read .real)))
    (fun i => i.1.val<p.count) s i active injective

theorem frame {α : Type} [Inhabited α] (M : Algebra α) (p : Launch) (s : State α)
    (r : RegionName) (o : Nat)
    (miss : r≠p.destination ∨ ∀ i : TileIndex [p.block],i.1.val<p.count → o≠i.1.val*p.stride) :
    (execution M p s).val.mem r o=s.mem r o := by
  rw [execution_memory,expected_scatter]
  exact State.masked_scatter_frame _ _ _ _ _ _ _
    (miss.imp id (fun h i _ => h i)) s

theorem source_traceSafe {A : Type} [Inhabited A] (M : Algebra A) (p : Launch) (bounds : RegionName → Nat) (s : State A)
    (destination : ∀ i : Fin p.block, i.val < p.count →
      i.val * p.stride < bounds p.destination)
    (incoming : ∀ i : Fin p.block, i.val < p.count → i.val < bounds p.incoming) :
    FP.Structural.TraceSafe M bounds (index_select_cat_bwd_repaired_kernel p) s := by
  simp (maxSteps := 1400000) [FP.Structural.TraceSafe, index_select_cat_bwd_repaired_kernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute,
    Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask, Safety.addressSafe,
    Safety.maskActive, step, FP.Structural.evalExpr, evalComputeOp, evalOp_unfold,
    store, Option.bind, numeric, bop, natLt, numericLt, numericEq,
    ofFloat, toFloat, Region.cast, State.setReg,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Int.ofNat_lt, Int.toNat_mul]
  refine ⟨?_, ?_, ?_⟩
  · intro i active
    simpa [active, Int.toNat_mul] using destination i active
  · intro i active
    simpa [active] using incoming i active
  · intro i active
    simpa [active, Int.toNat_mul] using destination i active


#axiomsClean source_traceSafe
#axiomsClean readback
#axiomsClean frame
#axiomsClean execution
#axiomsClean execution_memory
end
end VeriTile.Bench.Repairs.IndexSelectBwd.ActualSource

namespace VeriTile.Bench.Repairs.IndexSelectBwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

private def job (p : Launch) : LaunchProgram := programOf (Interface.invocation Exact.back (fun _ _ => default) p)

private theorem run_pointwise (M : Algebra Ext) (p : Launch) (s : State Ext)
    (stride : p.stride = 1) (count : p.count ≤ p.block) :
    ∃ t, exec M (index_select_cat_bwd_repaired_kernel p) s = some t ∧
      t.mem = fun r o => if r=p.destination ∧ o<p.count then
        .mk .real (ActualSource.scalar M ((s.mem p.destination o).read .real) ((s.mem p.incoming o).read .real))
        else s.mem r o := by
  let t := ActualSource.execution M p s
  refine ⟨t.val,t.property,?_⟩
  funext r o
  by_cases h : r=p.destination ∧ o<p.count
  · rw [if_pos h,h.1]
    exact ActualSource.readback M p s stride (⟨o,lt_of_lt_of_le h.2 count⟩,()) h.2
  · rw [if_neg h]
    apply ActualSource.frame
    by_cases hr : r=p.destination
    · right
      intro j active
      rw [stride,Nat.mul_one]
      intro eq
      exact h ⟨hr,eq.symm ▸ active⟩
    · exact Or.inl hr

specification equivalence (p : Launch) (R : Rules) :
    original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_one_program R.assumptions (original p) (candidate p) rfl
    (gp := job p) (gq := job p) rfl rfl
  intro M allowed vals dom bounds inb initial cells
  rcases dom.1 with ⟨stride,count,small⟩
  let q : Launch := {p with block := tailBlock p.count}
  have cover : q.count ≤ q.block := Interface.tailBlock_covers p.count small
  let s := ((job p).on (index_select_cat_bwd_repaired_kernel p) M).initial initial
  have sameInit : ((job p).on (index_select_cat_bwd_repaired_kernel q) M).initial initial = s := rfl
  have access : ∀ i : Fin p.block, i.val < p.count → i.val < bounds p.destination ∧ i.val < bounds p.incoming := by
    intro i active
    exact ⟨inb.2.1 (0 : Fin 2) (i,()) active,inb.2.1 (1 : Fin 2) (i,()) active⟩
  obtain ⟨a,ha,am⟩ := run_pointwise M p s stride count
  obtain ⟨b,hb,bm⟩ := run_pointwise M q s stride cover
  have mem : a.mem=b.mem := am.trans bm.symm
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds [(job p).on (index_select_cat_bwd_repaired_kernel p) M] initial
    rw [scheduleSafe_singleton]
    apply ActualSource.source_traceSafe
    · intro i active; simpa [stride] using (access i active).1
    · intro i active; exact (access i active).2
  · change ScheduleSafe bounds [(job p).on (index_select_cat_bwd_repaired_kernel q) M] initial
    rw [scheduleSafe_singleton]
    apply ActualSource.source_traceSafe
    · intro i active
      let i' : Fin p.block := ⟨i.val,lt_of_lt_of_le active count⟩
      have ac : i'.val < p.count := active
      simpa [q,stride,i'] using (access i' ac).1
    · intro i active
      exact (access ⟨i.val,lt_of_lt_of_le active count⟩ active).2
  · change runSchedule [(job p).on (index_select_cat_bwd_repaired_kernel p) M] initial = some a
    rwa [runSchedule_singleton]
  · change runSchedule [(job p).on (index_select_cat_bwd_repaired_kernel q) M] initial = some b
    rwa [runSchedule_singleton]
  · intro o j active; rw [mem]; rfl
  · intro r o outside
    rw [am]
    have miss : ¬(r=p.destination ∧ o<p.count) := by
      rintro ⟨same,h⟩
      have no := outside.1 (0 : Fin 1) (⟨o,lt_of_lt_of_le h count⟩,()) h
      exact (no.resolve_left (by simpa [IO.FP.io,windows,programIO,memory,outputs] using same)) rfl
    simpa only [if_neg miss] using (congrFun (congrFun (Invocation.initial_mem ((job p).on (index_select_cat_bwd_repaired_kernel p) M) initial) r) o)
  · intro r o outside
    rw [←mem,am]
    have miss : ¬(r=p.destination ∧ o<p.count) := by
      rintro ⟨same,h⟩
      have no := outside.1 (0 : Fin 1) (⟨o,lt_of_lt_of_le h count⟩,()) h
      exact (no.resolve_left (by simpa [IO.FP.io,windows,programIO,memory,outputs] using same)) rfl
    simpa only [if_neg miss] using (congrFun (congrFun (Invocation.initial_mem ((job p).on (index_select_cat_bwd_repaired_kernel p) M) initial) r) o)

private def witnessLaunch : Launch := ⟨"destination","incoming",1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessLaunch).Inputs,
      IO.FP.admissible witnessLaunch vals ∧ StandardInputs (IO.FP.io witnessLaunch) vals ∧
      ∃ bounds s, (IO.FP.io witnessLaunch).InBounds bounds vals ∧
        (IO.FP.io witnessLaunch).InputCells vals s := by
  let vals : (IO.FP.io witnessLaunch).Inputs := fun i _ => defaultValue (IO.FP.io witnessLaunch).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessLaunch).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨rfl,by decide,by decide⟩,?_,bounds,s,?_,?_⟩
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j active
      change Fin 2 at i
      fin_cases i <;> (change Fin 1 × PUnit at j; have eq : j = (0,()) := Subsingleton.elim _ _; subst j; decide)
    · intro i j active
      change Fin 1 at i
      fin_cases i
      change Fin 1 × PUnit at j
      have eq : j = (0,()) := Subsingleton.elim _ _
      subst j
      decide
    · intro i; exact i.elim0
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.IndexSelectBwd.RoundedFP
