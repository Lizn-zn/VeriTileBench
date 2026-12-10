import bench.tritonbench_g.int8_quantization.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002 Safety
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]
theorem actual_prefix_safe (M : Algebra α) (ops : Model.Primitives α) (p : Parameters)
    (s : State α) (bounds : RegionName → Nat)
    (input : ∀ i, Model.active p s i → Model.offset p s i < bounds xRegion) :
    traceSafeList M bounds (Revision002.segment p 0 8) s := by
  simp [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,
    safeOp_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Model.backend,Option.bind,
    numericLt,numericLe,numericEq,natLt,natLe,bop,numeric,ofFloat,toFloat,
    Region.cast,ComputeDType.eraseDType,integralMod,integralFloorDiv]
  intro i first second
  simp only [Broadcast.leftIndex,Broadcast.rightIndex,add_zero,zero_add,
    ←Int.natCast_add,←Int.natCast_mul,signed_nonnegative,↓reduceIte,
    ←Int.natCast_ediv,←Int.natCast_emod,signed_mod,signed_mod_pulled] at first second ⊢
  simp only [←Int.natCast_add,←Int.natCast_mul,signed_mod_pulled,signed_mod,
    signed_lt,signed_toNat] at first second ⊢
  try simp only [←Int.natCast_add,←Int.natCast_mul,signed_lt,signed_toNat] at second ⊢
  exact input (i,PUnit.unit) ⟨first,second⟩

/-- The complete scalar/reduction middle has no memory effects. This proof
checks every actual statement, including its conditional branch. -/
theorem actual_middle_safe (M : Algebra α) (ops : Model.Primitives α) (p : Parameters)
    (s : State α) (bounds : RegionName → Nat) :
    traceSafeList M bounds (Revision002.segment p 8 13) s := by
  apply SourceSafety.trace_from_steps
  intro st member t
  simp only [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,List.drop,List.take,
    List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    cases query : p.query <;>
      simp [stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
        traceSafeList_unfold,step,evalOp_unfold,evalExpr,Option.bind,query]
  all_goals split <;> trivial

theorem actual_stores_safe (M : Algebra α) (ops : Model.Primitives α) (p : Parameters)
    (positive : 0 < p.width) (s : State α) (bounds : RegionName → Nat)
    (output : ∀ i, Model.active p s i → Model.offset p s i < bounds outRegion)
    (scale : Model.group p s < bounds scaleRegion) :
    traceSafeList M bounds (Revision002.segment p 21 2) (registers M ops p positive s) := by
  simp [Revision002.segment,_per_block_int8_repairedKernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Model.backend,Option.bind,numericEq,bop,numeric,
    FP.Structural.store,Region.cast,ComputeDType.eraseDType,
    VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy.masked_scatter_regs]
  exact ⟨fun i u active => output (i,u) active,scale⟩

theorem actual_candidate_middle_safe (M : Algebra α) (ops : Model.Primitives α) (p : Parameters)
    (s : State α) (bounds : RegionName → Nat) :
    Safety.traceSafeList M bounds (BiasFold.segment p 8 13) s := by
  apply SourceSafety.trace_from_steps
  intro st member t
  simp only [BiasFold.segment,_per_block_int8_repaired_candidateKernel,ComputeKernel.surfaceBody,List.drop,List.take,
    List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    cases query : p.query <;>
      simp [Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
        Safety.traceSafeList_unfold,step,evalOp_unfold,evalExpr,Option.bind,query]
  all_goals split <;> trivial


#axiomsClean actual_prefix_safe
#axiomsClean actual_middle_safe
#axiomsClean actual_candidate_middle_safe
#axiomsClean actual_stores_safe
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
