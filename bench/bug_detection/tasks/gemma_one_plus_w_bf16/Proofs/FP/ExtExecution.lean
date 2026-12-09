import bench.bug_detection.tasks.gemma_one_plus_w_bf16.Proofs.FP.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSNorm.Model
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile

/-! The Gemma RMSNorm pair on the rounded-real carrier: execution, output cells
and memory safety. The proofs are those of `Execution`; nothing in them depends
on the carrier. -/
namespace VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.SourceGraph.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.SourceGraph (source originalSource candidateSource)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset matrix_bound)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1800

def execution (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    {t : State Ext // run M (source candidate rows width).surfaceBody s = some t} := by
  cases candidate
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr,
      evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
      ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl

def gemmaScale (M : Algebra Ext) (s : State Ext) (j : Nat) : Ext :=
  M.binary (some .fp32) .real .add (M.literal (some .fp32) .real 1.0)
    (M.fp32Load ((s.mem "weight" j).read .real))

def result (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i =>
    let z := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.normalized M rows width 2048.0 s i
    let scale := gemmaScale M s i.2.1.val
    if candidate then M.binary none .bf16 .mul
      (M.cast none .real .bf16 z) (M.cast none .real .bf16 scale)
    else M.cast none .real .bf16 (M.binary (some .fp32) .real .mul z scale)

theorem execution_mem (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    (execution M candidate rows width s).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M candidate rows width s i))) s).mem := by
  cases candidate <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals simp only [offset, result, gemmaScale, VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.normalized,
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares, VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.widenedInput, bop, ofFloat, toFloat,
    Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
    Bool.false_eq_true, ↓reduceIte, id_eq]
  all_goals rfl

theorem output_cell (M : Algebra Ext) (candidate : Bool) (rows width : Nat)
    (s : State Ext) (i : TileIndex [rows,width]) :
    (execution M candidate rows width s).val.mem "out" (offset i) =
      Cell.mk .bf16 (result M candidate rows width s i) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows width = TileShape.linearIndex [rows,width] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,width]

theorem output_zero (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext)
    (rowPositive : 0 < rows) (widthPositive : 0 < width) :
    (execution M candidate rows width s).val.mem "out" 0 =
      Cell.mk .bf16 (result M candidate rows width s
        (⟨0,rowPositive⟩,⟨0,widthPositive⟩,PUnit.unit)) := by
  simpa only [offset, Nat.zero_mul, Nat.zero_add] using
    output_cell M candidate rows width s (⟨0,rowPositive⟩,⟨0,widthPositive⟩,PUnit.unit)

theorem safe (M : Algebra Ext) (candidate : Bool) (rows width : Nat)
    (b : RegionName → Nat) (x : rows*width ≤ b "x") (w : width ≤ b "weight")
    (y : rows*width ≤ b "out") (s : State Ext) :
    Safety.traceSafeList M b (source candidate rows width).surfaceBody s := by
  cases candidate <;> simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs, TileShape.dropInsertedIndex]
  all_goals simp only [Safety.safeOp.eq_def, true_and, and_true]
  all_goals exact ⟨fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) x,
    fun j => Nat.lt_of_lt_of_le j.isLt w,
    fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) y⟩


end
end VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.SourceGraph.OnExt
