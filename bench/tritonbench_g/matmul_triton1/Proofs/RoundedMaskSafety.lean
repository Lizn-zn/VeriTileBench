import bench.tritonbench_g.matmul_triton1.Proofs.RoundedMaskFull
namespace VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
open VeriTile Triton FP.Structural RoundedExt Revision001
open MaskRuntime (prelude loopBody loopStatement epilogue source_decomposition loopStatement_eq)
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory masked_readback_active)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem actual_dot (rnd : Rounding) (plans : Plans) {m k n : Nat}
    (a : TileIndex [m,k]→Ext) (b : TileIndex [k,n]→Ext) :
    (model rnd plans).dotWithOptions (some .fp32) {allowTF32:=some Bool.false} (batch:=[]) a b =
      some (dotValues rnd (some .fp32) ⟨id,none,none,.real⟩ plans.dots [] a b none) := rfl

private theorem pureList_safe (M : Algebra β) [Inhabited β] (bounds : RegionName → Nat)
    (code : List ComputeStmt) :
    (∀ statement ∈ code, ∀ s, Safety.stepSafe M bounds statement s) →
      ∀ s, Safety.traceSafeList M bounds code s := by
  induction code with
  | nil => intro _ s; simp
  | cons statement rest ih =>
    intro allSafe s
    apply Safety.traceSafeList_cons_intro (allSafe statement (by simp) s)
    intro next _
    exact ih (fun stmt member => allSafe stmt (List.mem_cons.mpr (Or.inr member))) next

theorem prelude_safe (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (bounds : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList (model rnd plans) bounds (prelude p) s := by
  apply pureList_safe
  simp [prelude,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,
    VeriTile.Bench.Repairs.MatmulTriton1.Kernel.matmul_kernel_mask_hoistedKernel,ComputeKernel.surfaceBody,ComputeKernel.withScalarArguments,
    ScalarArgument.integer,ScalarArgument.statement,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
    Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask]

theorem body_safe (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext) (k : Nat)
    (h : RuntimeInvariant rnd plans p initial k current)
    (ha : ∀ i : Core.AIndex p, Core.row p initial i.1<p.rows →
      i.2.1.val<p.innerSize-k*p.blockInner → Core.aOffset p initial k i<bounds p.input)
    (hb : ∀ i : Core.BIndex p, i.1.val<p.innerSize-k*p.blockInner →
      Core.column p initial i.2.1<p.columns → Core.bOffset p initial k i<bounds p.weight) :
    Safety.traceSafeList (model rnd plans) bounds (loopBody p)
      (current.setReg "k" .nat [] (fun _ => k)) := by
  have hm := h.metadata "m_size" p.rows (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hn := h.metadata "n_size" p.columns (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hk := h.metadata "k_size" p.innerSize (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hsx := h.metadata "stride_xk" p.inputInner (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hsy := h.metadata "stride_yk" p.weightInner (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  simp [loopBody,loopStatement,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,
    VeriTile.Bench.Repairs.MatmulTriton1.Kernel.matmul_kernel_mask_hoistedKernel,ComputeKernel.surfaceBody,ComputeKernel.withScalarArguments,
    ScalarArgument.integer,ScalarArgument.statement,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
    Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,
    h.memory,h.offm,h.offn,h.rowMask,h.columnMask,h.offk,h.aptrs,h.bptrs,h.acc,hm,hn,hk,hsx,hsy,
    seed,State.setReg,actual_dot]
  constructor
  · intro i j u hr hk
    cases u
    simpa only [hr,hk,if_true] using ha (i,j,()) hr hk
  · intro i j u hk hc
    cases u
    simpa only [hk,hc,if_true] using hb (i,j,()) hk hc

theorem epilogue_safe (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext)
    (h : RuntimeInvariant rnd plans p initial (Core.steps p) current)
    (hc : ∀ i : Core.CIndex p, Core.active p initial i → Core.cOffset p initial i<bounds p.output) :
    Safety.traceSafeList (model rnd plans) bounds (epilogue p) current := by
  have hm := h.metadata "m_size" p.rows (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hn := h.metadata "n_size" p.columns (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  simp [epilogue,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,
    VeriTile.Bench.Repairs.MatmulTriton1.Kernel.matmul_kernel_mask_hoistedKernel,ComputeKernel.surfaceBody,ComputeKernel.withScalarArguments,
    ScalarArgument.integer,ScalarArgument.statement,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
    Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,
    numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,
    h.memory,h.offm,h.offn,h.rowMask,h.columnMask,h.cptrs,h.acc,hm,hn,
    VeriTile.Bench.Repairs.MatmulTriton1.DotProfile.algebra,State.setReg]
  intro i j u hr hc'
  cases u
  simpa [Core.active,Core.cOffset,hr,hc'] using hc (i,j,()) ⟨hr,hc'⟩

#axiomsClean prelude_safe
#axiomsClean body_safe
#axiomsClean epilogue_safe
private theorem body_execution_invariant (rnd : Rounding) (plans : Plans)
    (p : Core.Parameters) (initial current : State Ext) (k : Nat)
    (h : RuntimeInvariant rnd plans p initial k current) :
    RuntimeInvariant rnd plans p initial (k+1) (bodyExecution rnd plans p initial current k h).val :=
  bodyInvariant rnd plans p initial current k h

attribute [local irreducible] preludeExecution bodyExecution

theorem range_safe (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext) (k : Nat)
    (h : RuntimeInvariant rnd plans p initial k current)
    (ha : ∀ q (i : Core.AIndex p), Core.row p initial i.1<p.rows →
      i.2.1.val<p.innerSize-q*p.blockInner → Core.aOffset p initial q i<bounds p.input)
    (hb : ∀ q (i : Core.BIndex p), i.1.val<p.innerSize-q*p.blockInner →
      Core.column p initial i.2.1<p.columns → Core.bOffset p initial q i<bounds p.weight) :
    Safety.rangeSafe (model rnd plans) bounds "k" k
      (Core.steps p) 1 (loopBody p) current := by
  have aux : ∀ fuel k (current : State Ext), Core.steps p-k=fuel →
      RuntimeInvariant rnd plans p initial k current →
      Safety.rangeSafe (model rnd plans) bounds "k" k
        (Core.steps p) 1 (loopBody p) current := by
    intro fuel
    induction fuel using Nat.strong_induction_on with
    | h fuel ih =>
      intro k current count inv
      by_cases inside : k<Core.steps p
      · rw [Safety.rangeSafe_unfold]
        simp only [show ¬(1 : Nat)=0 by decide,if_false,inside,if_true]
        refine ⟨body_safe rnd plans p bounds initial current k inv (ha k) (hb k),?_⟩
        rw [(bodyExecution rnd plans p initial current k inv).property]
        exact ih (Core.steps p-(k+1)) (by omega) (k+1) _ rfl
          (body_execution_invariant rnd plans p initial current k inv)
      · rw [Safety.rangeSafe_unfold]
        simp only [show ¬(1 : Nat)=0 by decide,if_false,inside]
  exact aux _ k current rfl h

theorem loop_safe (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext)
    (h : RuntimeInvariant rnd plans p initial 0 current)
    (ha : ∀ q (i : Core.AIndex p), Core.row p initial i.1<p.rows →
      i.2.1.val<p.innerSize-q*p.blockInner → Core.aOffset p initial q i<bounds p.input)
    (hb : ∀ q (i : Core.BIndex p), i.1.val<p.innerSize-q*p.blockInner →
      Core.column p initial i.2.1<p.columns → Core.bOffset p initial q i<bounds p.weight) :
    Safety.stepSafe (model rnd plans) bounds (loopStatement p) current := by
  have hk := h.metadata "k_size" p.innerSize (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  rw [loopStatement_eq]
  simp [Safety.stepSafe_unfold,Safety.safeOp_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,
    evalOp_unfold,evalExpr,evalComputeOp,numeric,bop,integralFloorDiv,
    Option.bind,ComputeDType.eraseDType,hk,Core.steps,Core.inner]
  exact range_safe rnd plans p bounds initial current 0 h ha hb

theorem source_safe (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (bounds : RegionName → Nat) (initial : State Ext)
    (canonical : FiniteSource.Canonical p) (ready : FiniteIndex.Ready p)
    (pid : initial.pids 0 < FiniteIndex.count p)
    (ha : ∀ q (i : Core.AIndex p), Core.row p initial i.1<p.rows →
      i.2.1.val<p.innerSize-q*p.blockInner → Core.aOffset p initial q i<bounds p.input)
    (hb : ∀ q (i : Core.BIndex p), i.1.val<p.innerSize-q*p.blockInner →
      Core.column p initial i.2.1<p.columns → Core.bOffset p initial q i<bounds p.weight)
    (hc : ∀ i : Core.CIndex p, Core.active p initial i → Core.cOffset p initial i<bounds p.output) :
    TraceSafe (model rnd plans) bounds
      (VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted p) initial := by
  have small := SourceRuntime.scalar_parameters_small p canonical ready
  have pidSmall : initial.pids 0 < 2^64 := by have := ready.launch; omega
  have bmSmall : p.blockRows ≤ 2^64 := by have := ready.blockRows.2; omega
  have bnSmall : p.blockColumns ≤ 2^64 := by have := ready.blockColumns.2; omega
  have bkSmall : p.blockInner ≤ 2^64 := by have := ready.blockInner.2; omega
  have inv := preludeInvariant rnd plans p initial small pidSmall bmSmall bnSmall bkSmall
  unfold TraceSafe
  rw [source_decomposition,Safety.traceSafeList_append]
  refine ⟨prelude_safe rnd plans p bounds initial,?_⟩
  intro start ran
  have equal : start=(preludeExecution rnd plans p initial).val :=
    Option.some.inj (ran.symm.trans (preludeExecution rnd plans p initial).property)
  subst start
  obtain ⟨middle,loop,finalInv⟩ := loopExecution rnd plans p initial _ 0 (by omega) inv
  rw [Safety.traceSafeList_unfold]
  refine ⟨loop_safe rnd plans p bounds initial _ inv ha hb,?_⟩
  rw [dynamicLoop rnd plans p initial _ 0 inv,loop]
  exact epilogue_safe rnd plans p bounds initial middle finalInv hc

#axiomsClean range_safe
#axiomsClean loop_safe
#axiomsClean source_safe

end
end VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
