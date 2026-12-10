import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalFirst
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
def intRead (kind : Formats.IntegerKind) (value : Cell Ext) : Int :=
  match kind with
  | .i8 | .i16 | .i32 | .i64 => value.read .int
  | .u8 | .u16 | .u32 | .u64 => (value.read .nat : Int)
  | .boolean => if value.read .bool then 1 else 0

def intSecondIndex (kind : Formats.IntegerKind) (s : State Ext) (V : RegionName)
    (size block : Nat) : Nat :=
  TileShape.leftmostIntArgMax (fun lane : Fin block =>
    if lane.val<size then intRead kind (s.mem V lane.val) else kind.padding)

theorem intSecond_run (kind : Formats.IntegerKind) (rest : Algebra Ext) (s : State Ext)
    (V : RegionName) (I O : Region .int) (size block : Nat) :
    ∃ t, FP.Structural.exec rest (JITSource.argmax_kernel_2_repairedKernel V I O (JITInteger.sourceType kind) block)
      (s.setReg "mid_size" .int [] (fun _ => (size : Int)))=some t ∧
      t.mem=(s.write (Region.cast O) 0 (.mk .int
        ((s.mem (Region.cast I) (intSecondIndex kind s V size block)).read .int))).mem := by
  cases kind <;>
    simp [JITInteger.sourceType, JITSource.argmax_kernel_2_repairedKernel, ComputeKernel.surfaceBody, FP.Structural.exec,
      run, step, evalExpr, evalComputeOp, evalOp_unfold,
      TileShape.axisDim, TileShape.insertAxisIndex, TileShape.eraseAxis,
      ofFloat, toFloat, bop, numeric, numericLt, numericEq, natLt, TileShape.discreteIntArgMax,
      intSecondIndex, intRead, Option.bind, store, TileShape.allIndices, Region.cast,
      Formats.IntegerKind.padding, Formats.IntegerKind.lower, Formats.IntegerKind.exponent,
      Formats.IntegerKind.signed, Formats.IntegerKind.bits, Op.boolToInt,
      -Nat.cast_add, -Nat.cast_mul, ← Int.natCast_add, ← Int.natCast_mul]
  all_goals try rfl
  have lanes : (fun lane : Fin block =>
      if lane.val < size ∧ (s.mem V lane.val).read .bool = Bool.true then (1 : Int) else 0) =
      (fun lane : Fin block => if lane.val < size then
        (if (s.mem V lane.val).read .bool then (1 : Int) else 0) else 0) := by
    funext lane
    by_cases h : lane.val < size <;> simp [h]
  let finish (winner : Nat) :=
    (s.write (Region.cast O) 0 (.mk .int ((s.mem (Region.cast I) winner).read .int))).mem
  exact congrArg finish (congrArg TileShape.leftmostIntArgMax lanes)

theorem intSecond_safe (kind : Formats.IntegerKind) (rest : Algebra Ext) (s : State Ext)
    (V : RegionName) (I O : Region .int) (size block : Nat) (bounds : RegionName → Nat)
    (values : ∀ i, i < size → i < bounds V)
    (selected : intSecondIndex kind s V size block < bounds (Region.cast I))
    (output : 0 < bounds (Region.cast O)) :
    TraceSafe rest bounds (JITSource.argmax_kernel_2_repairedKernel V I O (JITInteger.sourceType kind) block)
      (s.setReg "mid_size" .int [] (fun _ => (size : Int))) := by
  cases kind <;>
    simp [TraceSafe, JITInteger.sourceType, JITSource.argmax_kernel_2_repairedKernel,
      ComputeKernel.surfaceBody, Safety.traceSafeList_unfold,
      Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
      Safety.addressSafe_unfold, Safety.maskActive_unfold,
      run, step, evalExpr, evalComputeOp, evalOp_unfold,
      TileShape.axisDim, TileShape.insertAxisIndex, TileShape.eraseAxis,
      ofFloat, toFloat, bop, numeric, numericLt, numericEq, natLt,
      TileShape.discreteIntArgMax, intSecondIndex, intRead,
      Option.bind, store, TileShape.allIndices, Region.cast, Op.boolToInt,
      Formats.IntegerKind.padding,Formats.IntegerKind.lower,Formats.IntegerKind.exponent,
      Formats.IntegerKind.signed,Formats.IntegerKind.bits] at selected ⊢
  all_goals refine ⟨fun _ hi => values _ hi, ?_, output⟩
  all_goals try exact selected
  have lanes : (fun lane : Fin block =>
      if lane.val < size ∧ (s.mem V lane.val).read .bool = Bool.true then (1 : Int) else 0) =
      (fun lane : Fin block => if lane.val < size then
        (if (s.mem V lane.val).read .bool then (1 : Int) else 0) else 0) := by
    funext lane
    by_cases h : lane.val < size <;> simp [h]
  intro _
  exact (congrArg (fun f => TileShape.leftmostIntArgMax f < bounds (Region.cast I)) lanes).mpr selected

#axiomsClean intSecond_run
#axiomsClean intSecond_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
