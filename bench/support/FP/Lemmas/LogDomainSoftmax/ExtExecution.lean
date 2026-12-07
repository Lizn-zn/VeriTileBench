import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.LogDomainSoftmax.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedExec
open VeriTile.Triton.FP.LogSoftmax (source originalSource candidateSource)
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1800

def execution (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) (positive : 0 < width) :
    {t : State Ext // run M (source candidate rows width).surfaceBody s = some t} := by
  cases candidate
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr,
      evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
      ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, TileShape.axisDim, positive]
    rfl

def offset {rows width : Nat} (i : TileIndex [rows,width]) : Nat :=
  i.1.val * width + i.2.1.val

alias matrix_bound := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.matrix_bound

def widen (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,width] :=
  fun i => M.cast (some .fp32) .bf16 .real ((s.mem "x" (offset i)).read .bf16)

def maxima (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,1] :=
  M.reduceMax (some .fp32) (shape:=[rows,width]) 1 Bool.true (widen M rows width s)

def center (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,width] :=
  fun i => M.binary (some .fp32) .real .sub (widen M rows width s i)
    (maxima M rows width s (i.1,(0 : Fin 1),PUnit.unit))

def exponent (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,width] :=
  fun i => M.unary (some .fp32) .exp (center M rows width s i)

def totals (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,1] :=
  M.reduceSum (some .fp32) (shape:=[rows,width]) 1 Bool.true (exponent M rows width s)

def output32 (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    Values Ext .real [rows,width] :=
  fun i =>
    let total := totals M rows width s (i.1,(0 : Fin 1),PUnit.unit)
    if candidate then M.unary (some .fp32) .exp
      (M.binary (some .fp32) .real .sub (center M rows width s i)
        (M.unary (some .fp32) .log total))
    else M.binary (some .fp32) .real .div (exponent M rows width s i) total

def result (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i => M.cast none .real .bf16 (output32 M candidate rows width s i)

theorem execution_mem (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext) (positive : 0 < width) :
    (execution M candidate rows width s positive).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M candidate rows width s i))) s).mem := by
  cases candidate <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals simp only [offset, result, output32, totals, exponent, center, maxima, widen, bop, ofFloat, toFloat,
    Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
    Bool.false_eq_true, ↓reduceIte, id_eq]
  all_goals rfl

theorem output_cell (M : Algebra Ext) (candidate : Bool) (rows width : Nat)
    (s : State Ext) (positive : 0 < width) (i : TileIndex [rows,width]) :
    (execution M candidate rows width s positive).val.mem "out" (offset i) =
      Cell.mk .bf16 (result M candidate rows width s i) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows width = TileShape.linearIndex [rows,width] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,width]

theorem safe (M : Algebra Ext) (candidate : Bool) (rows width : Nat)
    (b : RegionName → Nat) (x : rows*width ≤ b "x")
    (y : rows*width ≤ b "out") (s : State Ext) (positive : 0 < width) :
    Safety.traceSafeList M b (source candidate rows width).surfaceBody s := by
  cases candidate <;> simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs, TileShape.dropInsertedIndex, TileShape.axisDim, positive]
  all_goals simp only [Safety.safeOp.eq_def, true_and, and_true]
  all_goals exact ⟨fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) x,
    fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) y⟩

#axiomsClean execution
#axiomsClean execution_mem
#axiomsClean output_cell
#axiomsClean safe
end
end VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedExec

