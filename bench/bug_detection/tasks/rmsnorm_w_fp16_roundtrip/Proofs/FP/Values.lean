import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.bug_detection.tasks.rmsnorm_w_fp16_roundtrip.Proofs.FP.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words

namespace VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph
open VeriTile.Bench.Lemmas.RMSNorm VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier model scale value16 value32
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 9000000

def witnessState : State Carrier where
  mem := fun q _ =>
    if q = "x" then Cell.mk .bf16 (value16 x16)
    else if q = "weight" then Cell.mk .real (value32 weight32)
    else Cell.mk .bf16 (value16 zero16)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem x_cell (i : Nat) :
    (witnessState.mem "x" i).read .bf16 = value16 x16 := by
  simp [witnessState]

theorem weight_cell (i : Nat) :
    (witnessState.mem "weight" i).read .real = value32 weight32 := by
  simp [witnessState]

theorem widened_at (rest : Algebra Carrier) (rows width : Nat) (i : TileIndex [rows,width]) :
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.widenedInput (model rest) rows width witnessState i = value32 x32 := by
  simp only [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.widenedInput, x_cell]
  exact congrArg value32 input_widens

def squaredLanes (rest : Algebra Carrier) (rows width : Nat) : Values Carrier .real [rows,width] :=
  fun i => (model rest).binary (some .fp32) .real .mul (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.widenedInput (model rest) rows width witnessState i)
    (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.widenedInput (model rest) rows width witnessState i)

theorem square_lane (rest : Algebra Carrier) (rows width : Nat) (i : TileIndex [rows,width]) :
    squaredLanes rest rows width i = value32 square := by
  simp only [squaredLanes, widened_at]
  exact congrArg value32 input_square

theorem sum_squares_at (rest : Algebra Carrier) (rows : Nat) (row : Fin rows) :
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares (model rest) rows 2048 witnessState (row,(0 : Fin 1),PUnit.unit) = value32 totalSquare := by
  have lanes : (fun j : Fin 2048 => (squaredLanes rest rows 2048 (row,j,PUnit.unit)).2) =
      (fun _ => square) := by
    funext j
    exact congrArg Prod.snd (square_lane rest rows 2048 (row,j,PUnit.unit))
  have folded := congrArg (fun f : Fin 2048 → FP.Value .fp32 => value32
    ((List.finRange 2048).foldl (fun acc j => FP.add .ieeeValue acc (f j)) zero32)) lanes
  exact (sum_row rest (some .fp32) (squaredLanes rest rows 2048) row).trans
    (folded.trans (congrArg value32 columns_sum))

theorem norm_one (rest : Algebra Carrier) (rows : Nat) (i : TileIndex [rows,2048]) :
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.normalized (model rest) rows 2048 2048 witnessState i = value32 one32 := by
  have mean : (model rest).binary (some .fp32) .real .div (value32 totalSquare) (value32 width32) =
      value32 square := congrArg value32 width_divide
  have variance : (model rest).binary (some .fp32) .real .add (value32 square) (value32 eps32) =
      value32 square := congrArg value32 epsilon_rounds_away
  have sum := sum_squares_at rest rows i.1
  simp only [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.normalized, widened_at, sum, width_literal, eps_literal, mean, variance, rsqrt_word]
  exact congrArg value32 normalized_one

theorem result_value (rest : Algebra Carrier) (candidate : Bool) (rows : Nat) (i : TileIndex [rows,2048]) :
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.result (model rest) candidate rows 2048 2048 witnessState i = value16 (expected candidate) := by
  simp only [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.result, VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.scale, weight_cell, norm_one]
  cases candidate
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact congrArg value16 (weight_outputs Bool.false)
  · simp only [↓reduceIte]
    change value16 (FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue
      (VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph.asHalf weight32) one32)) = _
    exact congrArg value16 (weight_outputs Bool.true)

#axiomsClean x_cell
#axiomsClean weight_cell
#axiomsClean widened_at
#axiomsClean square_lane
#axiomsClean sum_squares_at
#axiomsClean norm_one
#axiomsClean result_value
end
end VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph
