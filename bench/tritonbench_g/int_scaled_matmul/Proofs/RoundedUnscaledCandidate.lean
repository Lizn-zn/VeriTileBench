import bench.tritonbench_g.int_scaled_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Model

/-! Generalize the existing CopyFree completion and safety proof from its native Word carrier to Ext. The actual backend connection is proved separately. -/
namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedCopyFree
open VeriTile Triton FP.Structural RoundedExt Revision001 BlockWord
open GridExecution (Outside atProgram)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 28000
set_option linter.unusedSimpArgs false
theorem correctness (rest : Algebra Ext) (p : Parameters)
    (positive : 0<p.blockInner) (initial : State Ext)
    (hw : ∀ i j,active p initial i → active p initial j →
      outputOffset p initial i=outputOffset p initial j → i=j) :
    ∃ final,exec (backend rest) (Kernels.unscaledCopyFree p) initial=some final ∧
      Post p initial final (outputValue p initial) := by
  inline_lets =>
    let start := preludeExecution rest p initial
    obtain ⟨mid,ran,hi⟩ := loopExecution rest p positive initial start.val 0 (by omega)
      (preludeInvariant rest p initial)
    simp only [Nat.zero_mul] at ran
    let last := CopyFree.finish rest p initial mid hi
    refine ⟨last.val,?_,?_,?_⟩
    · change run (backend rest) (Kernels.unscaledCopyFree p).surfaceBody initial=some last.val
      rw [CopyFree.decomposition,run_append,run_append,start.property]
      simp [run,step,evalOp_unfold,bind,pure,ran]
      exact last.property
    · intro i active
      rw [CopyFree.finish_memory]
      exact VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy.masked_readback_active _ _ _ _ _ i active hw
    · intro r o frame
      rw [CopyFree.finish_memory]
      exact State.masked_scatter_frame _ _ _ _ _ _ _ (frame.imp id (fun h i _=>h i)) _

private theorem singleton_safe (M : Algebra Ext) (bounds : RegionName → Nat)
    (st : ComputeStmt) (s : State Ext) :
    Safety.traceSafeList M bounds [st] s ↔ Safety.stepSafe M bounds st s := by
  rw [Safety.traceSafeList_cons]
  simp

private theorem safe_block_pair (M : Algebra Ext)
    (precision : Option ComputeDType) (bounds : RegionName → Nat)
    (s : State Ext) (r : RegionName)
    (base : Op .nat []) (parent : List Nat) (shape : TileShape) (strides : List Nat)
    (row col : Op .nat []) :
    Safety.safeOp M precision bounds s (.makeBlockPtrDynOffsets r base parent shape strides [row,col]) ↔
      Safety.safeOp M precision bounds s base ∧ Safety.safeOp M precision bounds s row ∧
        Safety.safeOp M precision bounds s col := by
  rw [Safety.safeOp_unfold]
  simp

attribute [local simp 2000] safe_block_pair

theorem epilogue_safe (M : Algebra Ext) (p : Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext)
    (h : Invariant p initial (steps p) current)
    (ho : ∀ r c,r<p.rows → c<p.columns →
      r*p.outputRowStride+c*p.outputColumnStride<bounds p.output) :
    Safety.traceSafeList (backend M) bounds (CopyFree.epilogue p) current := by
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

theorem safe (rest : Algebra Ext) (p : Parameters) (positive : 0<p.blockInner)
    (bounds : RegionName → Nat)
    (ha : ∀ r k,r<p.rows → k<p.inner → r*p.inputRowStride+k*p.inputInnerStride<bounds p.input)
    (hb : ∀ k c,k<p.inner → c<p.columns → k*p.weightInnerStride+c*p.weightColumnStride<bounds p.weight)
    (ho : ∀ r c,r<p.rows → c<p.columns → r*p.outputRowStride+c*p.outputColumnStride<bounds p.output)
    (initial : State Ext) :
    TraceSafe (backend rest) bounds (Kernels.unscaledCopyFree p) initial := by
  inline_lets =>
    let start := preludeExecution rest p initial
    have startInv := preludeInvariant rest p initial
    obtain ⟨mid,executed,midInv⟩ := loopExecution rest p positive initial start.val 0 (by omega) startInv
    simp only [Nat.zero_mul] at executed
    change Safety.traceSafeList (backend rest) bounds (Kernels.unscaledCopyFree p).surfaceBody initial
    rw [CopyFree.decomposition,Safety.traceSafeList_append]
    refine ⟨?_,?_⟩
    · rw [Safety.traceSafeList_append]
      refine ⟨BlockSafety.prelude_safe rest p bounds initial,?_⟩
      intro s hs
      rw [start.property] at hs
      cases hs
      rw [singleton_safe,Safety.stepSafe]
      simpa only [Nat.zero_mul,Safety.safeOp_unfold,evalOp_unfold,true_and] using BlockSafety.loop_safe rest p positive bounds initial start.val 0
        (by omega) startInv ha hb
    · intro final hf
      rw [run_append,start.property] at hf
      simp [run,step,evalOp_unfold,bind,pure,executed] at hf
      cases hf
      exact epilogue_safe rest p bounds initial mid midInv ho
def one (rest : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) :=
  exec (backend rest) (Kernels.unscaledCopyFree p) (GridExecution.atProgram s pid)
theorem single_logical (M : Algebra Ext) (p : Parameters)
    (hgeo : Geometry.Valid (geometry p)) (hBK : 0<p.blockInner)
    (ha : p.input≠p.output) (hb : p.weight≠p.output)
    (initial current : State Ext) (hout : Outside p.output initial current) (pid : Nat) :
    ∃ final, one M p pid current=some final ∧
      GridExecution.Post p.output (Geometry.address (geometry p))
        (fun x : LogicalIndex p => Cell.mk .int (logicalDot p initial x.1.val x.2.val))
        (Geometry.Owns (geometry p) pid) current final := by
  let s := atProgram current pid
  have hw : ∀ i j, active p s i → active p s j → outputOffset p s i=outputOffset p s j → i=j := by
    intro i j hi hj he
    apply Geometry.offset_injective (geometry p) hgeo pid i j hi hj
    simpa only [s,offset_at] using he
  obtain ⟨final,he,hread,hframe⟩ := correctness M p hBK s hw
  refine ⟨final,he,?_,?_⟩
  · intro x hx
    obtain ⟨i,hr,hc⟩ := hx
    have hi : active p s i := Geometry.owns_active (geometry p) pid x i hr hc
    have ho : outputOffset p s i=Geometry.address (geometry p) x := by
      rw [show s=atProgram current pid from rfl,offset_at]
      simp only [Geometry.offset,Geometry.address,hr,hc]
    rw [← ho,hread i hi,output_logical p hBK s i hi]
    change Cell.mk .int (logicalDot p s (Geometry.outRow (geometry p) pid i)
      (Geometry.outColumn (geometry p) pid i))=_
    rw [hr,hc,logical_preserved p initial s ha hb hout]
  · intro r o h
    apply hframe r o
    rcases h with h|h
    · exact Or.inl h
    · right
      intro i hi
      let x := Geometry.index (geometry p) pid i hi
      have hx : Geometry.Owns (geometry p) pid x := ⟨i,rfl,rfl⟩
      have ho : outputOffset p s i=Geometry.address (geometry p) x := by
        exact offset_at p current pid i
      rw [ho]
      exact h x hx


#axiomsClean correctness
#axiomsClean safe
#axiomsClean single_logical
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedCopyFree
