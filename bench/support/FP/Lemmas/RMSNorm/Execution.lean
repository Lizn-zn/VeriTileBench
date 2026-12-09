import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import Mathlib.Tactic.DSimpPercent
import Mathlib.Util.TermReduce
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
import bench.support.FP.Lemmas.RMSNorm.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1800

def offset {rows width : Nat} (i : TileIndex [rows,width]) : Nat := i.1.val*width+i.2.1.val

theorem matrix_bound {rows width : Nat} (r : Fin rows) (j : Fin width) :
    r.val * width + j.val < rows * width := by
  have next := Nat.mul_le_mul_right width (Nat.succ_le_of_lt r.isLt)
  rw [Nat.succ_mul] at next
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left j.isLt _) next

namespace Generic

def execution (M : Algebra α) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (s : State α) :
    {t : State α // run M (source candidate rows width divisor).surfaceBody s = some t} := by
  cases candidate
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody, run, step,
      evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
      ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl

def widenedInput (M : Algebra α) (rows width : Nat) (s : State α) :
    Values α .real [rows,width] :=
  fun i => M.cast (some .fp32) .bf16 .real ((s.mem "x" (offset i)).read .bf16)

def sumSquares (M : Algebra α) (rows width : Nat) (s : State α) :=
  M.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true
    (fun i => M.binary (some .fp32) .real .mul (widenedInput M rows width s i)
      (widenedInput M rows width s i))

def normalized (M : Algebra α) (rows width : Nat) (divisor : ℝ) (s : State α) :
    Values α .real [rows,width] :=
  fun i =>
    let mean := M.binary (some .fp32) .real .div
      (sumSquares M rows width s (i.1,(0 : Fin 1),PUnit.unit)) (M.literal (some .fp32) .real divisor)
    let variance := M.binary (some .fp32) .real .add mean (M.literal (some .fp32) .real 0.000001)
    M.binary (some .fp32) .real .mul (widenedInput M rows width s i)
      (M.unary (some .fp32) .rsqrt variance)

def scale (M : Algebra α) (candidate : Bool) (s : State α) (j : Nat) : α :=
  let loaded := M.fp32Load ((s.mem "weight" j).read .real)
  if candidate then
    M.cast (some .fp32) .fp16 .real (M.cast (some .fp32) .real .fp16 loaded)
  else loaded

def result (M : Algebra α) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (s : State α) : Values α .bf16 [rows,width] :=
  fun i => M.cast none .real .bf16
    (M.binary (some .fp32) .real .mul (scale M candidate s i.2.1.val)
      (normalized M rows width divisor s i))

theorem execution_mem (M : Algebra α) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (s : State α) :
    (execution M candidate rows width divisor s).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M candidate rows width divisor s i))) s).mem := by
  cases candidate <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals simp only [offset, result, scale, normalized, sumSquares, widenedInput,
    bop, ofFloat, toFloat, Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
    Bool.false_eq_true, ↓reduceIte, id_eq]
  all_goals rfl

theorem output_cell (M : Algebra α) (candidate : Bool) (rows width : Nat)
    (divisor : ℝ) (s : State α) (i : TileIndex [rows,width]) :
    (execution M candidate rows width divisor s).val.mem "out" (offset i) =
      Cell.mk .bf16 (result M candidate rows width divisor s i) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows width = TileShape.linearIndex [rows,width] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,width]

theorem safe (M : Algebra α) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (b : RegionName → Nat) (x : rows*width ≤ b "x") (w : width ≤ b "weight")
    (y : rows*width ≤ b "out") (s : State α) :
    Safety.traceSafeList M b (source candidate rows width divisor).surfaceBody s := by
  cases candidate <;>
    simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody,
      Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp,
      Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
      evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
      ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
      State.scatter_regs, TileShape.dropInsertedIndex]
  all_goals simp only [Safety.safeOp.eq_def, true_and, and_true]
  all_goals
    exact ⟨fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) x,
      fun j => Nat.lt_of_lt_of_le j.isLt w,
      fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) y⟩

end Generic

/- The pair-carrier formulas keep their original unfolding equations. Downstream
proofs rewrite the named intermediate tensors after unfolding one stage. -/
abbrev execution := Generic.execution (α := Carrier)

abbrev widenedInput (M : Algebra Carrier) (rows width : Nat) (s : State Carrier) :
    Values Carrier .real [rows,width] :=
  delta% (Generic.widenedInput M rows width s)

theorem widenedInput_paired : Generic.widenedInput (α := Carrier) = widenedInput := rfl

abbrev sumSquares (M : Algebra Carrier) (rows width : Nat) (s : State Carrier) :=
  dsimp% only [widenedInput_paired] (delta% (Generic.sumSquares M rows width s))

theorem sumSquares_paired : Generic.sumSquares (α := Carrier) = sumSquares := rfl

abbrev normalized (M : Algebra Carrier) (rows width : Nat) (divisor : ℝ) (s : State Carrier) :
    Values Carrier .real [rows,width] :=
  dsimp% only [sumSquares_paired, widenedInput_paired] (delta% (Generic.normalized M rows width divisor s))

theorem normalized_paired : Generic.normalized (α := Carrier) = normalized := rfl

abbrev scale (M : Algebra Carrier) (candidate : Bool) (s : State Carrier) (j : Nat) : Carrier :=
  delta% (Generic.scale M candidate s j)

theorem scale_paired : Generic.scale (α := Carrier) = scale := rfl

abbrev result (M : Algebra Carrier) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (s : State Carrier) : Values Carrier .bf16 [rows,width] :=
  dsimp% only [scale_paired, normalized_paired] (delta% (Generic.result M candidate rows width divisor s))

theorem execution_mem (M : Algebra Carrier) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (s : State Carrier) :
    (execution M candidate rows width divisor s).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M candidate rows width divisor s i))) s).mem :=
  Generic.execution_mem M candidate rows width divisor s

theorem output_cell (M : Algebra Carrier) (candidate : Bool) (rows width : Nat)
    (divisor : ℝ) (s : State Carrier) (i : TileIndex [rows,width]) :
    (execution M candidate rows width divisor s).val.mem "out" (offset i) =
      Cell.mk .bf16 (result M candidate rows width divisor s i) :=
  Generic.output_cell M candidate rows width divisor s i

theorem safe (M : Algebra Carrier) (candidate : Bool) (rows width : Nat) (divisor : ℝ)
    (b : RegionName → Nat) (x : rows*width ≤ b "x") (w : width ≤ b "weight")
    (y : rows*width ≤ b "out") (s : State Carrier) :
    Safety.traceSafeList M b (source candidate rows width divisor).surfaceBody s :=
  Generic.safe M candidate rows width divisor b x w y s

#axiomsClean execution
#axiomsClean execution_mem
#axiomsClean output_cell
#axiomsClean matrix_bound
#axiomsClean safe
end
end VeriTile.Bench.Lemmas.RMSNorm.SourceGraph

