import bench.tritonbench_g.rotary_transform_ops.Proofs.TypedGrid
import VeriTile.Triton.Float.StructuralSafety

/-! Access safety of the actual typed quotation. The source prefixes and
successor states are the existing execution witnesses; no replacement runner
or numerical condition is used. -/
namespace VeriTile.Bench.Repairs.RotaryTransformOps.Actual
open VeriTile.Triton FP.Structural TypedExecution
open VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits (fold_writes_regs)
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

theorem setup_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α)
    (cu : s.varlen = Bool.true → initial.pids 1+1 < bounds "cu") :
    Safety.traceSafeList M bounds
      ((kernel s Bool.true Bool.true).surfaceBody.take 6) initial := by
  by_cases hv : s.varlen = Bool.true <;> by_cases ht : s.offsetTensor = Bool.true
  all_goals
    simp [kernel,KernelSource.source,KernelSource.source64_64,hv,ht,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel_xorKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel_xorKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,TypedExecution.indicesCount,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeOp_unfold,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
      FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      integralFloorDiv,integralMod,ofFloat,toFloat,FloatDType.numericDType,
      FloatDType.toTileDType,ComputeDType.eraseDType,Option.bind]
  all_goals exact ⟨Nat.lt_trans (Nat.lt_succ_self _) (cu hv),cu hv⟩

theorem indices_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α)
    (offset : s.offsetTensor = Bool.true → initial.pids 1 < bounds "offsets") :
    Safety.traceSafeList M bounds ((continuation s).take (TypedExecution.indicesCount s))
      (setup M s Bool.true Bool.true initial).val := by
  by_cases hv : s.varlen = Bool.true <;> by_cases ht : s.offsetTensor = Bool.true
  all_goals
    simp [continuation,ifBody,setup,kernel,KernelSource.source,KernelSource.source64_64,hv,ht,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel_xorKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel_xorKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,TypedExecution.indicesCount,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeOp_unfold,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
      FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      integralFloorDiv,integralMod,ofFloat,toFloat,FloatDType.numericDType,
      FloatDType.toTileDType,ComputeDType.eraseDType,Option.bind]
  all_goals exact offset ht

/-- Window bounds for the full rotary prefix and the two coefficient tables.
Only the source mask decides whether a lane needs backing. -/
structure AccessBounds (s : Shape) (u : State α) (bounds : RegionName → Nat) : Prop where
  data : ∀ lane col, ProgramModel.active s u lane col Bool.true →
    ProgramModel.dataOffset s u lane col < bounds "x" ∧
      ProgramModel.dataOffset s u lane col < bounds (outputRegion s)
  coefficient : ∀ lane pair, ProgramModel.hasCoefficient s u lane pair →
    ProgramModel.coefficientOffset s u lane pair < bounds "cos" ∧
      ProgramModel.coefficientOffset s u lane pair < bounds "sin"

theorem loads_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α) (bound : AccessBounds s initial bounds) :
    Safety.traceSafeList M bounds ((payload s).take (loadsCount s))
      (indices M s initial).val := by
  have hcos (lane pair : Nat) (hr : (ProgramModel.row s initial lane : Int)+ProgramModel.shift s initial<s.coefficientRows)
      (hp : pair<s.half) := (bound.coefficient lane pair ⟨hr,hp⟩).1
  have hsin (lane pair : Nat) (hr : (ProgramModel.row s initial lane : Int)+ProgramModel.shift s initial<s.coefficientRows)
      (hp : pair<s.half) := (bound.coefficient lane pair ⟨hr,hp⟩).2
  have hx (lane col : Nat) (hr : (ProgramModel.row s initial lane : Int)<ProgramModel.sequenceLength s initial)
      (hc : col<2*s.half) := (bound.data lane col ⟨hr,hc⟩).1
  have hhigh (lane pair : Nat) (hr : (ProgramModel.row s initial lane : Int)<ProgramModel.sequenceLength s initial)
      (hp : pair<s.half) : ProgramModel.dataOffset s initial lane pair+s.half<bounds "x" := by
    simpa only [ProgramModel.dataOffset,Nat.add_assoc] using hx lane (pair+s.half) hr (by omega)
  by_cases hv : s.varlen = Bool.true <;> by_cases ht : s.offsetTensor = Bool.true <;>
    by_cases hi : s.interleaved = Bool.true
  all_goals
    simp (config := { maxSteps := 80000 }) [payload,loadsCount,branchBody,continuation,ifBody,
      indices,setup,kernel,KernelSource.source,KernelSource.source64_64,hv,ht,hi,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel_xorKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel_xorKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,TypedExecution.indicesCount,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeOp_unfold,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
      FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      integralFloorDiv,integralMod,ofFloat,toFloat,FloatDType.numericDType,
      FloatDType.toTileDType,ComputeDType.eraseDType,Option.bind]
  all_goals
    simp [ProgramModel.row,ProgramModel.shift,ProgramModel.sequenceLength,
      ProgramModel.dataOffset,ProgramModel.dataBase,ProgramModel.coefficientOffset,hv,ht,
      Int.natCast_add,Int.natCast_mul] at hcos hsin hx hhigh
  all_goals refine ⟨?_,?_,?_,?_⟩
  all_goals intro lane col hr hc
  all_goals first
    | exact hcos lane.val (col.val/2) hr hc
    | exact hcos lane.val col.val hr hc
    | exact hsin lane.val (col.val/2) hr hc
    | exact hsin lane.val col.val hr hc
    | exact hx lane.val col.val hr hc
    | exact hx lane.val col.val hr (by omega)
    | exact hx lane.val (col.val+(col.val+1)%2*2-1) hr hc
    | exact Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hhigh lane.val col.val hr hc)
    | exact hhigh lane.val col.val hr hc

end
end VeriTile.Bench.Repairs.RotaryTransformOps.Actual


namespace VeriTile.Bench.Repairs.RotaryTransformOps.Actual
open VeriTile.Triton FP.Structural TypedExecution
open VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits (fold_writes_regs)
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

theorem stores_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α) (bound : AccessBounds s initial bounds) :
    Safety.traceSafeList M bounds ((payload s).drop (loadsCount s))
      (loads M s initial).val := by
  have ho (lane col : Nat) (hr : (ProgramModel.row s initial lane : Int)<ProgramModel.sequenceLength s initial)
      (hc : col<2*s.half) := (bound.data lane col ⟨hr,hc⟩).2
  have hhigh (lane pair : Nat) (hr : (ProgramModel.row s initial lane : Int)<ProgramModel.sequenceLength s initial)
      (hp : pair<s.half) : ProgramModel.dataOffset s initial lane pair+s.half<bounds (outputRegion s) := by
    simpa only [ProgramModel.dataOffset,Nat.add_assoc] using ho lane (pair+s.half) hr (by omega)
  by_cases hv : s.varlen = Bool.true <;> by_cases ht : s.offsetTensor = Bool.true <;>
    by_cases hi : s.interleaved = Bool.true <;> by_cases hc : s.conjugate = Bool.true
  all_goals
    simp (config := { maxSteps := 150000 }) [payload,loadsCount,branchBody,continuation,ifBody,
      loads,indices,setup,kernel,KernelSource.source,KernelSource.source64_64,hv,ht,hi,hc,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.TensorOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.ScalarOffsets.rotary_kernel_index_cseKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.TensorOffsets.rotary_kernel_xorKernel,
      VeriTile.Bench.Repairs.RotaryTransformTileChecked.Ops.ScalarOffsets.rotary_kernel_xorKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,TypedExecution.indicesCount,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeOp_unfold,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
      FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,store,↓fold_writes_regs,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      integralFloorDiv,integralMod,ofFloat,toFloat,FloatDType.numericDType,
      FloatDType.toTileDType,ComputeDType.eraseDType,Option.bind]
  all_goals
    simp [ProgramModel.row,ProgramModel.sequenceLength,ProgramModel.dataOffset,
      ProgramModel.dataBase,hv,Int.natCast_add,Int.natCast_mul] at ho hhigh
  all_goals repeat' apply And.intro
  all_goals intro lane col hr hd
  all_goals first
    | exact ho lane.val col.val hr hd
    | exact ho lane.val col.val hr (by omega)
    | exact Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (hhigh lane.val col.val hr hd)
    | exact hhigh lane.val col.val hr hd

#axiomsClean stores_safe
end
end VeriTile.Bench.Repairs.RotaryTransformOps.Actual


namespace VeriTile.Bench.Repairs.RotaryTransformOps.Actual
open VeriTile.Triton FP.Structural TypedExecution
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 32000
variable {α : Type} [Inhabited α]

/-- Compose through a known actual successor without reducing either program. -/
theorem append_safe {M : Algebra α} {bounds : RegionName → Nat}
    {before after : List ComputeStmt} {initial middle : State α}
    (first : Safety.traceSafeList M bounds before initial)
    (ran : FP.Structural.run M before initial=some middle)
    (last : Safety.traceSafeList M bounds after middle) :
    Safety.traceSafeList M bounds (before++after) initial := by
  apply (Safety.traceSafeList_append M bounds before after initial).mpr
  refine ⟨first,?_⟩
  intro next executed
  have eq : next=middle := Option.some.inj (executed.symm.trans ran)
  subst next
  exact last

theorem if_not_safe (M : Algebra α) (bounds : RegionName → Nat) (flag : Bool)
    (yes no : List ComputeStmt) (s : State α)
    (body : if flag then Safety.traceSafeList M bounds no s else Safety.traceSafeList M bounds yes s) :
    Safety.traceSafeList M bounds [.ifThenElse (.boolNot (.constBool flag)) yes no] s := by
  apply Safety.traceSafeList_cons_intro
  · cases flag <;> simpa [Safety.stepSafe,Safety.safeOp,evalOp_unfold] using body
  · intro t _
    exact Safety.traceSafeList_nil M bounds t

theorem if_safe (M : Algebra α) (bounds : RegionName → Nat) (cond : Op .bool [])
    (body : List ComputeStmt) (s : State α)
    (condition : Safety.safeOp M none bounds s cond)
    (safe : Safety.traceSafeList M bounds body s) :
    Safety.traceSafeList M bounds [.ifThen cond body] s := by
  apply Safety.traceSafeList_cons_intro
  · rw [Safety.stepSafe_unfold]
    refine ⟨condition,?_⟩
    cases evaluated : evalOp M none cond s with
    | none => trivial
    | some value =>
      by_cases active : value PUnit.unit=Bool.true
      · simp only [active,if_true]
        exact safe
      · simp only [active,Bool.false_eq_true,if_false]
  · intro t _
    exact Safety.traceSafeList_nil M bounds t

/-- Each slice is from the selected quotation and uses its execution witness. -/
theorem payload_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α) (bound : AccessBounds s initial bounds) :
    Safety.traceSafeList M bounds (payload s) (indices M s initial).val := by
  have joined := append_safe (loads_safe M s bounds initial bound)
    (loads M s initial).property (stores_safe M s bounds initial bound)
  exact Eq.mp (congrArg (fun code => Safety.traceSafeList M bounds code (indices M s initial).val)
    (List.take_append_drop (loadsCount s) (payload s))) joined

#axiomsClean payload_safe

alias continuation_tail_code := VeriTile.Bench.Repairs.RotaryTransformOps.TypedExecution.continuation_tail_code

theorem continuation_tail_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (u : State α) (hp : Safety.traceSafeList M bounds (payload s) u) :
    Safety.traceSafeList M bounds ((continuation s).drop (TypedExecution.indicesCount s)) u := by
  have selected : if s.interleaved then
      Safety.traceSafeList M bounds (interleavedBody s) u else
      Safety.traceSafeList M bounds (splitBody s) u := by
    cases hi : s.interleaved
    · change Safety.traceSafeList M bounds (splitBody s) u
      have eq : payload s=splitBody s := by simp only [payload,splitBody,hi]
      exact Eq.mp (congrArg (fun code => Safety.traceSafeList M bounds code u) eq) hp
    · change Safety.traceSafeList M bounds (interleavedBody s) u
      have eq : payload s=interleavedBody s := by simp only [payload,interleavedBody,hi]
      exact Eq.mp (congrArg (fun code => Safety.traceSafeList M bounds code u) eq) hp
  have branchRaw : Safety.traceSafeList M bounds
      [.ifThenElse (.boolNot (.constBool s.interleaved)) (splitBody s) (interleavedBody s)] u :=
    if_not_safe M bounds s.interleaved (splitBody s) (interleavedBody s) u selected
  exact Eq.mpr (congrArg (fun code => Safety.traceSafeList M bounds code u)
    (continuation_tail_code s)) branchRaw

theorem continuation_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α) (bound : AccessBounds s initial bounds)
    (offset : s.offsetTensor = Bool.true → initial.pids 1<bounds "offsets") :
    Safety.traceSafeList M bounds (continuation s) (setup M s Bool.true Bool.true initial).val := by
  have branch := continuation_tail_safe M s bounds (indices M s initial).val
    (payload_safe M s bounds initial bound)
  have joined := append_safe (indices_safe M s bounds initial offset)
    (indices M s initial).property branch
  exact Eq.mp (congrArg (fun code => Safety.traceSafeList M bounds code (setup M s Bool.true Bool.true initial).val)
    (List.take_append_drop (TypedExecution.indicesCount s) (continuation s))) joined

#axiomsClean continuation_safe

theorem guard_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat) (u : State α) :
    Safety.safeOp M none bounds u (guard s) := by
  have code : guard s=
      (.boolNot (.ge .int .nil
        (.castNatToInt (.mul .nat .nil (.ref .nat [] "pid_m") (.constNat s.blockM)))
        (.ref .int [] "seqlen"))) := by
    cases ht : s.offsetTensor <;>
      simp only [TypedExecution.guard,TypedExecution.guardOf,kernel,KernelSource.source,KernelSource.source64_64,
        ht,Bool.false_eq_true,if_false,if_true]
    all_goals rfl
  rw [code]
  simp only [Safety.safeOp_unfold,true_and]

theorem source_safe (M : Algebra α) (s : Shape) (bounds : RegionName → Nat)
    (initial : State α) (bound : AccessBounds s initial bounds)
    (cu : s.varlen = Bool.true → initial.pids 1+1<bounds "cu")
    (offset : s.offsetTensor = Bool.true → initial.pids 1<bounds "offsets")
    (cumulative64 offsets64 : Bool) :
    TraceSafe M bounds (kernel s cumulative64 offsets64) initial := by
  have tail : Safety.traceSafeList M bounds ((kernel s Bool.true Bool.true).surfaceBody.drop 6)
      (setup M s Bool.true Bool.true initial).val :=
    Eq.mpr (congrArg (fun code => Safety.traceSafeList M bounds code (setup M s Bool.true Bool.true initial).val)
      (source_tail s))
      (if_safe M bounds (guard s) (continuation s) _ (guard_safe M s bounds _)
        (continuation_safe M s bounds initial bound offset))
  have joined := append_safe (setup_safe M s bounds initial cu)
    (setup M s Bool.true Bool.true initial).property tail
  have canonical : TraceSafe M bounds (kernel s Bool.true Bool.true) initial :=
    Eq.mp (congrArg (fun code => Safety.traceSafeList M bounds code initial)
      (List.take_append_drop 6 (kernel s Bool.true Bool.true).surfaceBody)) joined
  exact Eq.mpr (congrArg (fun selected => TraceSafe M bounds selected initial)
    (kernel_carrier s cumulative64 offsets64)) canonical

#axiomsClean source_safe
end
end VeriTile.Bench.Repairs.RotaryTransformOps.Actual
