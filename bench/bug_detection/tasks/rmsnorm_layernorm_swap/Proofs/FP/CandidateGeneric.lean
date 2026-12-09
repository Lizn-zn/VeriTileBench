import bench.bug_detection.tasks.rmsnorm_layernorm_swap.Proofs.FP.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model

namespace VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic
open VeriTile Triton FP.Structural
open VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph (candidateSource)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset matrix_bound)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput)
noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1800

def execution (M : Algebra α) (rows width divisor : Nat) (s : State α) :
    {t : State α // run M (candidateSource rows width divisor).surfaceBody s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
  rfl

def centered (M : Algebra α) (rows width divisor : Nat) (s : State α) :
    Values α .real [rows,width] :=
  let x := widenedInput M rows width s
  let rowsum := M.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true x
  fun i => M.binary (some .fp32) .real .sub (x i)
    (M.binary (some .fp32) .real .div (rowsum (i.1,(0 : Fin 1),PUnit.unit))
      (M.literal (some .fp32) .real (divisor : ℝ)))

def squareLanes (M : Algebra α) (rows width divisor : Nat) (s : State α) :
    Values α .real [rows,width] :=
  fun i => M.binary (some .fp32) .real .mul (centered M rows width divisor s i)
    (centered M rows width divisor s i)

def centeredSum (M : Algebra α) (rows width divisor : Nat) (s : State α) :=
  M.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true (squareLanes M rows width divisor s)

def result (M : Algebra α) (rows width divisor : Nat) (s : State α) :
    Values α .bf16 [rows,width] :=
  fun i =>
    let mean := M.binary (some .fp32) .real .div
      (centeredSum M rows width divisor s (i.1,(0 : Fin 1),PUnit.unit))
      (M.literal (some .fp32) .real 2048.0)
    let variance := M.binary (some .fp32) .real .add mean (M.literal (some .fp32) .real 0.000001)
    let z := M.binary (some .fp32) .real .mul (centered M rows width divisor s i)
      (M.unary (some .fp32) .rsqrt variance)
    M.cast none .real .bf16 (M.binary (some .fp32) .real .mul
      (M.fp32Load ((s.mem "weight" i.2.1.val).read .real)) z)

theorem execution_mem (M : Algebra α) (rows width divisor : Nat) (s : State α) :
    (execution M rows width divisor s).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M rows width divisor s i))) s).mem := by
  simp only [execution]
  rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  simp only [offset, result, centeredSum, squareLanes, centered, widenedInput,
    bop, ofFloat, toFloat, Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
    id_eq]
  rfl

theorem output_cell (M : Algebra α) (rows width divisor : Nat)
    (s : State α) (i : TileIndex [rows,width]) :
    (execution M rows width divisor s).val.mem "out" (offset i) =
      Cell.mk .bf16 (result M rows width divisor s i) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows width = TileShape.linearIndex [rows,width] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,width]

theorem output_zero (M : Algebra α) (rows width divisor : Nat) (s : State α)
    (rowPositive : 0 < rows) (widthPositive : 0 < width) :
    (execution M rows width divisor s).val.mem "out" 0 =
      Cell.mk .bf16 (result M rows width divisor s
        (⟨0,rowPositive⟩,⟨0,widthPositive⟩,PUnit.unit)) := by
  simpa only [offset, Nat.zero_mul, Nat.zero_add] using
    output_cell M rows width divisor s (⟨0,rowPositive⟩,⟨0,widthPositive⟩,PUnit.unit)

theorem safe (M : Algebra α) (rows width divisor : Nat)
    (b : RegionName → Nat) (x : rows*width ≤ b "x") (w : width ≤ b "weight")
    (y : rows*width ≤ b "out") (s : State α) :
    Safety.traceSafeList M b (candidateSource rows width divisor).surfaceBody s := by
  simp [candidateSource, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs, TileShape.dropInsertedIndex]
  simp only [Safety.safeOp.eq_def, true_and, and_true]
  exact ⟨fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) x,
    fun j => Nat.lt_of_lt_of_le j.isLt w,
    fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) y⟩

end
end VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph.Generic
