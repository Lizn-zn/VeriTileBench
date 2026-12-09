import bench.support.FP.Rounded.Model
import VeriTile.Triton.DSL.PythonConstants
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.RMSNorm.Source
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import Mathlib.Tactic.DSimpPercent
import Mathlib.Util.TermReduce
import Mathlib.Data.Real.Sqrt
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSDivision.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.RMSDivision.RoundedExec
open VeriTile.Bench.Lemmas.RMSDivision.SourceGraph
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset matrix_bound)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput)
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

def normalized (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,width] :=
  fun i =>
    let squareSum := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares M rows width s (i.1,(0 : Fin 1),PUnit.unit)
    let mean := M.binary (some .fp32) .real .div squareSum (M.literal (some .fp32) .real 2048.0)
    let variance := M.binary (some .fp32) .real .add mean (M.literal (some .fp32) .real 0.000001)
    let f := widenedInput M rows width s i
    if candidate then M.binary (some .fp32) .real .div f (M.unary (some .fp32) .sqrt variance)
    else M.binary (some .fp32) .real .mul f (M.unary (some .fp32) .rsqrt variance)

def result (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i =>
    let z := normalized M candidate rows width s i
    let w := M.fp32Load ((s.mem "weight" i.2.1.val).read .real)
    M.cast none .real .bf16 (M.binary (some .fp32) .real .mul w z)

theorem execution_mem (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    (execution M candidate rows width s).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M candidate rows width s i))) s).mem := by
  cases candidate <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals simp only [offset, result, normalized,
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares, widenedInput, bop, ofFloat, toFloat,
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

#axiomsClean execution
#axiomsClean execution_mem
#axiomsClean output_cell
#axiomsClean output_zero
#axiomsClean safe
end
end VeriTile.Bench.Lemmas.RMSDivision.RoundedExec

