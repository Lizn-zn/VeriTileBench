import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Safety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value16 value32 zero16 zero32 sum_row)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput sumSquares)
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 1500000
set_option linter.unusedSimpArgs false

def witnessState : State Carrier where
  mem := fun q off =>
    if q="x" then Cell.mk .bf16 (value16 (sample (off%2048)))
    else if q="weight" then Cell.mk .real (value32 weightWord)
    else Cell.mk .bf16 (value16 zero16)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem matrix_cell (rows : Nat) (i : TileIndex [rows,2048]) :
    (witnessState.mem "x" (offset i)).read .bf16 = value16 (sample i.2.1.val) := by
  have remainder : (offset i)%2048=i.2.1.val := by
    simp only [offset]
    omega
  simp [witnessState,remainder]

theorem widened_lane (rest : Algebra Carrier) (rows : Nat) (i : TileIndex [rows,2048]) :
    widenedInput (model rest) rows 2048 witnessState i = value32 (inputWord i.2.1.val) := by
  rw [widenedInput,matrix_cell]
  exact congrArg value32 (widen_word i.2.1.val)

theorem weights_word (rest : Algebra Carrier) (j : TileIndex [2048]) :
    weights (model rest) 2048 witnessState j = value32 weightWord := by
  have cell : witnessState.mem "weight" j.1.val = Cell.mk .real (value32 weightWord) := by
    simp [witnessState]
  unfold weights
  rw [cell]
  rfl

theorem piece_lane (rest : Algebra Carrier) (rows q : Nat) (h : q<8) (i : TileIndex [rows,256]) :
    pieceInput (model rest) rows 2048 256 q witnessState i =
      value32 (inputWord (q*256+i.2.1.val)) := by
  have remainder : (i.1.val*2048+q*256+i.2.1.val)%2048=q*256+i.2.1.val := by
    have col : q*256+i.2.1.val<2048 := by omega
    omega
  have cell : (witnessState.mem "x" (i.1.val*2048+q*256+i.2.1.val)).read .bf16 =
      value16 (sample (q*256+i.2.1.val)) := by
    simp [witnessState,remainder]
  unfold pieceInput
  rw [cell]
  exact congrArg value32 (widen_word (q*256+i.2.1.val))

theorem original_total (rest : Algebra Carrier) (rows : Nat) (r : Fin rows) :
    sumSquares (model rest) rows 2048 witnessState (r,(0 : Fin 1),PUnit.unit) = value32 originalTotal := by
  let squares : Values Carrier .real [rows,2048] := fun i =>
    (model rest).binary (some .fp32) .real .mul (widenedInput (model rest) rows 2048 witnessState i)
      (widenedInput (model rest) rows 2048 witnessState i)
  have lanes : (fun j : Fin 2048 => (squares (r,j,PUnit.unit)).2) = (fun j => squareWord j.val) := by
    funext j
    have square : squares (r,j,PUnit.unit) = value32 (squareWord j.val) := by
      dsimp only [squares]
      rw [widened_lane rest rows (r,j,PUnit.unit)]
      exact congrArg value32 (square_word j.val)
    exact congrArg Prod.snd square
  have fold := congrArg (fun words : Fin 2048 → FP.Value .fp32 => value32
    ((List.finRange 2048).foldl (fun acc j => FP.add .ieeeValue acc (words j)) zero32)) lanes
  exact (sum_row rest (some .fp32) squares r).trans (fold.trans (congrArg value32 (first_part 2047)))

theorem part_total (rest : Algebra Carrier) (rows q : Nat) (h : q<8) (r : Fin rows) :
    pieceSum (model rest) rows 2048 256 q witnessState (r,(0 : Fin 1),PUnit.unit) =
      value32 (if q=0 then largeSquare else smallChunk) := by
  let squares : Values Carrier .real [rows,256] := fun i =>
    let x := pieceInput (model rest) rows 2048 256 q witnessState i
    (model rest).binary (some .fp32) .real .mul x x
  have lanes : (fun j : Fin 256 => (squares (r,j,PUnit.unit)).2) =
      (fun j => squareWord (q*256+j.val)) := by
    funext j
    have square : squares (r,j,PUnit.unit) = value32 (squareWord (q*256+j.val)) := by
      dsimp only [squares]
      rw [piece_lane rest rows q h (r,j,PUnit.unit)]
      exact congrArg value32 (square_word (q*256+j.val))
    exact congrArg Prod.snd square
  have fold := congrArg (fun words : Fin 256 → FP.Value .fp32 => value32
    ((List.finRange 256).foldl (fun acc j => FP.add .ieeeValue acc (words j)) zero32)) lanes
  exact (sum_row rest (some .fp32) squares r).trans (fold.trans (congrArg value32 (chunk_word q)))

def foldWord (carry : FP.Value .fp32) (index : Nat) : FP.Value .fp32 :=
  FP.add .ieeeValue carry (if 8-1-index=0 then largeSquare else smallChunk)

theorem step_at (rest : Algebra Carrier) (rows index : Nat) (acc : RowTotals rows) (r : Fin rows)
    (word : FP.Value .fp32) (stored : acc (r,(0 : Fin 1),PUnit.unit)=value32 word) :
    nextTotals (model rest) rows 2048 256 8 index witnessState acc (r,(0 : Fin 1),PUnit.unit) =
      value32 (foldWord word index) := by
  have part := part_total rest rows (8-1-index) (by omega) r
  unfold nextTotals
  rw [stored,part]
  rfl

theorem fold_at (rest : Algebra Carrier) (rows start count : Nat) (acc : RowTotals rows) (r : Fin rows)
    (word : FP.Value .fp32) (stored : acc (r,(0 : Fin 1),PUnit.unit)=value32 word) :
    foldTotals (model rest) rows 2048 256 8 witnessState start count acc (r,(0 : Fin 1),PUnit.unit) =
      value32 ((List.range' start count).foldl foldWord word) := by
  induction count generalizing start acc word with
  | zero => exact stored
  | succ n ih =>
    rw [foldTotals,List.range'_succ,List.foldl_cons]
    exact ih _ _ _ (step_at rest rows start acc r word stored)

theorem seed_zero (rest : Algebra Carrier) (rows : Nat) (r : Fin rows) :
    seedTotals (model rest) rows (r,(0 : Fin 1),PUnit.unit)=value32 zero32 := by
  change (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.model rest).literal (some .fp32) .real 0 = _
  have nonzeroEpsilon : (0:ℝ) ≠ (0.000001:ℝ) := by norm_num
  simpa [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.model,VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph.model,nonzeroEpsilon] using
    VeriTile.Bench.Lemmas.MaskFill.SourceGraph.literal_zero rest (some .fp32)

theorem candidate_total (rest : Algebra Carrier) (rows : Nat) (r : Fin rows) :
    candidateTotals (model rest) rows 2048 256 8 witnessState (r,(0 : Fin 1),PUnit.unit) =
      value32 candidateTotal := by
  have asRange := fold_at rest rows 0 8 (seedTotals (model rest) rows) r _ (seed_zero rest rows r)
  have exactWord : (List.range' 0 8).foldl foldWord zero32=candidateTotal := by
    rw [←VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.foldl_finRange_val 8 foldWord zero32]
    exact reverse_order_sum
  exact asRange.trans (congrArg value32 exactWord)

#axiomsClean matrix_cell
#axiomsClean widened_lane
#axiomsClean piece_lane
#axiomsClean weights_word
#axiomsClean original_total
#axiomsClean part_total
#axiomsClean fold_at
#axiomsClean candidate_total
end
end VeriTile.Triton.FP.ChunkedReduction
