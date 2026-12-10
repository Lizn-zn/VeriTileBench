import bench.tritonbench_g.int_scaled_matmul.Proofs.RoundedUnscaledReached
import bench.support.FP.Rounded.BackendCongruence

/-! Compose the actual reached states with integer-dot support, retaining the source loop and access safety. No requirement on unreachable arbitrary register states is imposed. -/
namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001 BlockWord Safety
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]
private theorem safe_block_pair (M : Algebra α) (precision : Option ComputeDType)
    (bounds : RegionName → Nat) (s : State α) (r : RegionName)
    (base : Op .nat []) (parent : List Nat) (shape : TileShape) (strides : List Nat)
    (row col : Op .nat []) :
    Safety.safeOp M precision bounds s (.makeBlockPtrDynOffsets r base parent shape strides [row,col]) ↔
      Safety.safeOp M precision bounds s base ∧ Safety.safeOp M precision bounds s row ∧
        Safety.safeOp M precision bounds s col := by
  rw [Safety.safeOp_unfold]
  simp

attribute [local simp 2000] safe_block_pair

private theorem singleton_safe (M : Algebra α) (bounds : RegionName → Nat)
    (st : ComputeStmt) (s : State α) :
    Safety.traceSafeList M bounds [st] s ↔ Safety.stepSafe M bounds st s := by
  rw [Safety.traceSafeList_cons]
  simp

/-- Pointer formation in the actual source prelude performs no memory access. -/
theorem prelude_safe_actual (M : Algebra α) (p : Parameters)
    (bounds : RegionName → Nat) (s : State α) :
    Safety.traceSafeList M bounds (prelude p) s := by
  apply PureSafety.trace
  intro st member current
  dsimp only [prelude,original,int_scaled_matmul_matmul_surface,VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointers_copy_freeKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointers_shared_indicesKernel,
    ComputeKernel.surfaceBody,List.take] at member
  simp only [List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl)
  all_goals simp [Safety.stepSafe,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem epilogue_safe_actual (M : Algebra α) (p : Parameters)
    (bounds : RegionName → Nat) (initial current : State α)
    (h : Invariant p initial (steps p) current)
    (ho : ∀ r c,r<p.rows → c<p.columns →
      r*p.outputRowStride+c*p.outputColumnStride<bounds p.output) :
    Safety.traceSafeList M bounds (epilogue p) current := by
  simp [epilogue,original,int_scaled_matmul_matmul_surface,VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointers_copy_freeKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointers_shared_indicesKernel,
    ComputeKernel.surfaceBody,
    singleton_safe,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,FP.Structural.step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,
    ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,
    Option.bind,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,
    h.pidm,h.pidn,h.acc,backend,TileShape.indexToList,
    BlockPtr.inBounds_2d_offsets,BlockPtr.address_2d_offsets]
  intro r c hr hc
  simpa only [Nat.mul_comm] using ho _ _ hr hc

theorem candidate_epilogue_safe_actual (M : Algebra Ext) (p : Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext)
    (h : Invariant p initial (steps p) current)
    (ho : ∀ r c,r<p.rows → c<p.columns →
      r*p.outputRowStride+c*p.outputColumnStride<bounds p.output) :
    Safety.traceSafeList M bounds (CopyFree.epilogue p) current := by
  simp [CopyFree.epilogue,VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledCopyFree,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledCopyFreeSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointers_copy_freeKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointers_shared_indicesKernel,
    ComputeKernel.surfaceBody,
    singleton_safe,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,FP.Structural.step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,
    ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,
    Option.bind,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,
    h.pidm,h.pidn,h.acc,backend,TileShape.indexToList,
    BlockPtr.inBounds_2d_offsets,BlockPtr.address_2d_offsets]
  intro r c hr hc
  simpa only [Nat.mul_comm] using ho _ _ hr hc


def selectKernel (folded : Bool) (p : Parameters) := if folded then Kernels.unscaledCopyFree p else Kernels.unscaled p
private def suffix (folded : Bool) (p : Parameters) := if folded then CopyFree.epilogue p else BlockWord.epilogue p
private theorem decomposition (folded : Bool) (p : Parameters) :
    (selectKernel folded p).surfaceBody=prelude p ++
      [.forRangeDyn "k" (.constNat 0) (.constNat p.inner) (.constNat p.blockInner) (body p)] ++ suffix folded p := by
  cases folded
  · exact source_decomposition p
  · exact CopyFree.decomposition p

theorem whole_run (M : Algebra Ext) (good : Good M) (folded : Bool) (p : Parameters)
    (positive : 0<p.blockInner) (s : State Ext) :
    exec (BlockWord.backend M) (selectKernel folded p) s=exec M (selectKernel folded p) s := by
  inline_lets =>
    let start := preludeExecution M p s
    have startInv := preludeInvariant M p s
    obtain ⟨mid,ran,midInv⟩:=loopExecution M p positive s start.val 0 (by omega) startInv
    simp only [Nat.zero_mul] at ran
    have hloop := range_backend_congruence (BlockWord.backend M) M "k" 0 p.inner p.blockInner
      (body p) (body_run M good p) (fun b t=>body_safe M good p t b) start.val
    have ranActual := hloop.1.symm.trans ran
    change run (BlockWord.backend M) (selectKernel folded p).surfaceBody s =
      run M (selectKernel folded p).surfaceBody s
    have pa : run M (prelude p) s=some start.val := prelude_actual M p s
    simp only [decomposition,run_append,start.property,pa,Option.bind_some]
    have rangeOld : range (BlockWord.backend M) "k" 0 p.inner p.blockInner (body p) (preludeExecution M p s).val=some mid := ran
    have rangeNew : range M "k" 0 p.inner p.blockInner (body p) (preludeExecution M p s).val=some mid := ranActual
    simp only [run,step,evalOp_unfold,bind,Option.bind,ran,ranActual,rangeOld,rangeNew]
    cases folded
    · exact (epilogueExecution M p s mid midInv).property.trans (epilogue_actual M p s mid midInv).symm
    · exact (CopyFree.finish M p s mid midInv).property.trans (candidate_epilogue_actual M p s mid midInv).symm

theorem whole_safe (M : Algebra Ext) (good : Good M) (folded : Bool) (p : Parameters)
    (positive : 0<p.blockInner) (bounds : RegionName → Nat)
    (ha : ∀ r t,r<p.rows → t<p.inner → r*p.inputRowStride+t*p.inputInnerStride<bounds p.input)
    (hb : ∀ t c,t<p.inner → c<p.columns → t*p.weightInnerStride+c*p.weightColumnStride<bounds p.weight)
    (ho : ∀ r c,r<p.rows → c<p.columns → r*p.outputRowStride+c*p.outputColumnStride<bounds p.output)
    (initial : State Ext) : TraceSafe M bounds (selectKernel folded p) initial := by
  inline_lets =>
    let start := preludeExecution M p initial
    have startInv := preludeInvariant M p initial
    obtain ⟨mid,ran,midInv⟩:=loopExecution M p positive initial start.val 0 (by omega) startInv
    simp only [Nat.zero_mul] at ran
    have oldsafe := BlockSafety.loop_safe M p positive bounds initial start.val 0 (by omega) startInv ha hb
    simp only [Nat.zero_mul] at oldsafe
    have hloop := range_backend_congruence (BlockWord.backend M) M "k" 0 p.inner p.blockInner
      (body p) (body_run M good p) (fun b t=>body_safe M good p t b) start.val
    have ranActual := hloop.1.symm.trans ran
    have actualSafe := (hloop.2 bounds).mp oldsafe
    change traceSafeList M bounds (selectKernel folded p).surfaceBody initial
    rw [decomposition,traceSafeList_append]
    refine ⟨?_,?_⟩
    · rw [traceSafeList_append]
      refine ⟨prelude_safe_actual M p bounds initial,?_⟩
      intro t ht
      rw [prelude_actual] at ht
      cases ht
      rw [singleton_safe,stepSafe]
      simpa only [safeOp_unfold,evalOp_unfold,true_and] using actualSafe
    · intro t ht
      rw [run_append,prelude_actual] at ht
      have done : range M "k" 0 p.inner p.blockInner (body p) (preludeExecution M p initial).val=some mid := ranActual
      simp [run,step,evalOp_unfold,bind,pure,done] at ht
      subst t
      cases folded
      · exact epilogue_safe_actual M p bounds initial mid midInv ho
      · exact candidate_epilogue_safe_actual M p bounds initial mid midInv ho

#axiomsClean whole_run
#axiomsClean whole_safe
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
