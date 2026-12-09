import bench.bug_detection.tasks.rmsnorm_no_upcast.Proofs.FP.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile

/-! The bf16 RMSNorm candidate on the rounded-real carrier: execution, output
cells and memory safety, for any backend whose bf16 sum is supported. The
proofs are those of `Execution`; nothing in them depends on the carrier. -/
namespace VeriTile.Bench.BugDetection.rmsnorm_no_upcast.SourceGraph.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.BugDetection.rmsnorm_no_upcast.SourceGraph (candidateSource)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset matrix_bound)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1300

/-- The bf16 sum along an axis, as the backend computes it. -/
def typedSum (M : Algebra Ext) {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Ext .bf16 shape) : Values Ext .bf16 (TileShape.reduceShape shape ax keep) :=
  (M.reduceSumTyped none .bf16 ax keep a).getD fun _ => Ext.nan

def HasTypedSum (M : Algebra Ext) : Prop :=
  ∀ {shape : TileShape} (ax : Fin shape.length) (keep : Bool) (a : Values Ext .bf16 shape),
    M.reduceSumTyped none .bf16 ax keep a = some (typedSum M ax keep a)

def execution (M : Algebra Ext) (supported : HasTypedSum M)
    (rows width : Nat) (s : State Ext) :
    {t : State Ext // run M (candidateSource rows width).surfaceBody s = some t} := by
  unfold HasTypedSum at supported
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, supported]
  rfl

def bfInput (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i => M.cast none .bf16 .bf16 ((s.mem "x" (offset i)).read .bf16)

def squares (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i => M.binary none .bf16 .mul (bfInput M rows width s i) (bfInput M rows width s i)

def rowSum (M : Algebra Ext) (rows width : Nat) (s : State Ext) :=
  typedSum M (shape := [rows,width]) 1 Bool.true (squares M rows width s)

def variance (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,1] :=
  fun i =>
    let mean := M.binary none .real .div (M.cast (some .fp32) .bf16 .real (rowSum M rows width s i))
      (M.literal none .real 2048.0)
    let narrow := M.cast none .real .bf16 mean
    let eps := M.cast none .real .bf16 (M.literal none .real 0.000001)
    M.cast none .bf16 .bf16 (M.binary (some .fp32) .bf16 .add narrow eps)

def inverse (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,1] :=
  fun i => M.cast none .real .bf16 (M.unary (some .fp32) .rsqrt
    (M.cast (some .fp32) .bf16 .real (variance M rows width s i)))

def normalized (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i => M.cast none .bf16 .bf16 (M.binary (some .fp32) .bf16 .mul (bfInput M rows width s i)
    (inverse M rows width s (i.1,(0 : Fin 1),PUnit.unit)))

def result (M : Algebra Ext) (rows width : Nat) (s : State Ext) :
    Values Ext .bf16 [rows,width] :=
  fun i =>
    let w := M.cast none .real .bf16 (M.fp32Load ((s.mem "weight" i.2.1.val).read .real))
    M.cast none .bf16 .bf16 (M.binary none .bf16 .mul w (normalized M rows width s i))

theorem execution_mem (M : Algebra Ext) (supported : HasTypedSum M)
    (rows width : Nat) (s : State Ext) :
    (execution M supported rows width s).val.mem =
      ((TileShape.allIndices [rows,width]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16 (result M rows width s i))) s).mem := by
  simp only [execution]
  rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  simp only [offset, result, normalized, inverse, variance, rowSum, squares, bfInput,
    bop, ofFloat, toFloat, Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply, id_eq]
  rfl

theorem output_cell (M : Algebra Ext) (supported : HasTypedSum M) (rows width : Nat)
    (s : State Ext) (i : TileIndex [rows,width]) :
    (execution M supported rows width s).val.mem "out" (offset i) = Cell.mk .bf16 (result M rows width s i) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows width = TileShape.linearIndex [rows,width] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,width]

theorem output_zero (M : Algebra Ext) (supported : HasTypedSum M) (rows width : Nat)
    (s : State Ext) (r : 0 < rows) (c : 0 < width) :
    (execution M supported rows width s).val.mem "out" 0 =
      Cell.mk .bf16 (result M rows width s (⟨0,r⟩,⟨0,c⟩,PUnit.unit)) := by
  simpa only [offset, Nat.zero_mul, Nat.zero_add] using
    output_cell M supported rows width s (⟨0,r⟩,⟨0,c⟩,PUnit.unit)

theorem safe (M : Algebra Ext) (supported : HasTypedSum M) (rows width : Nat)
    (b : RegionName → Nat) (x : rows*width ≤ b "x") (w : width ≤ b "weight")
    (y : rows*width ≤ b "out") (s : State Ext) :
    Safety.traceSafeList M b (candidateSource rows width).surfaceBody s := by
  unfold HasTypedSum at supported
  simp [candidateSource, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs, TileShape.dropInsertedIndex, supported]
  simp only [Safety.safeOp.eq_def, true_and, and_true]
  exact ⟨fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) x,
    fun j => Nat.lt_of_lt_of_le j.isLt w,
    fun i j => Nat.lt_of_lt_of_le (matrix_bound i j) y⟩


end
end VeriTile.Bench.BugDetection.rmsnorm_no_upcast.SourceGraph.OnExt
