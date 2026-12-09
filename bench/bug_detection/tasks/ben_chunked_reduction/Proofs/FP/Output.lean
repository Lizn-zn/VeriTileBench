import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Values

namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value16 value32)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput sumSquares)
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 1600000
set_option linter.unusedSimpArgs false

theorem reciprocal_word (rest : Algebra Carrier) (candidate : Bool) :
    (model rest).unary (some .fp32) .rsqrt (value32 (variance candidate)) =
      value32 (reciprocal candidate) := by
  change (if variance candidate=variance Bool.false then value32 (reciprocal Bool.false)
    else if variance candidate=variance Bool.true then value32 (reciprocal Bool.true)
    else (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.model rest).unary (some .fp32) .rsqrt (value32 (variance candidate))) = _
  cases candidate
  · rw [if_pos rfl]
  · rw [if_neg (by decide +kernel : variance Bool.true ≠ variance Bool.false),if_pos rfl]

theorem result_word (rest : Algebra Carrier) (candidate : Bool) (rows : Nat) (divisor : ℝ)
    (divisorIsWidth : divisor=2048) (acc : RowTotals rows) (r : Fin rows) (j : Fin 2048)
    (first : j.val=0) (rowTotal : acc (r,(0 : Fin 1),PUnit.unit)=value32 (total candidate)) :
    result (model rest) rows 2048 divisor witnessState acc (r,j,PUnit.unit) =
      value16 (outputWord candidate) := by
  have widen : widenedInput (model rest) rows 2048 witnessState (r,j,PUnit.unit)=value32 large32 := by
    rw [widened_lane rest rows (r,j,PUnit.unit)]
    simp only [inputWord,first,if_true]
  have denom : (model rest).literal (some .fp32) .real divisor=value32 VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.width32 := by
    rw [divisorIsWidth]
    exact VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.width_literal rest
  have epsilon : (model rest).literal (some .fp32) .real 0.000001=value32 VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.eps32 :=
    VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.eps_literal rest
  have mean : (model rest).binary (some .fp32) .real .div (value32 (total candidate))
      (value32 VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.width32)=value32 (variance candidate) := congrArg value32 (divide_width candidate)
  have shifted : (model rest).binary (some .fp32) .real .add (value32 (variance candidate))
      (value32 VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.eps32)=value32 (variance candidate) := congrArg value32 (epsilon_rounds candidate)
  unfold result
  dsimp only
  rw [rowTotal,denom,mean,epsilon,shifted,reciprocal_word,widen,weights_word]
  exact congrArg value16 (rounded_output candidate)

def source (candidate : Bool) (rows : Nat) :=
  if candidate then candidateSource rows 2048 256 8 else originalSource rows 2048

def execution (rest : Algebra Carrier) (candidate : Bool) (rows : Nat) :
    {t : State Carrier // run (model rest) (source candidate rows).surfaceBody witnessState = some t} := by
  cases candidate
  · exact VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.execution (model rest) Bool.false rows 2048 2048.0 witnessState
  · exact candidateExecution (model rest) rows 2048 256 8 witnessState

theorem output_cell (rest : Algebra Carrier) (candidate : Bool) (rows : Nat)
    (r : Fin rows) (j : Fin 2048) (first : j.val=0) :
    (execution rest candidate rows).val.mem "out" (offset (r,j,PUnit.unit)) =
      Cell.mk .bf16 (value16 (outputWord candidate)) := by
  cases candidate
  · have read := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.output_cell (model rest) Bool.false rows 2048 2048.0 witnessState (r,j,PUnit.unit)
    have value := result_word rest Bool.false rows 2048.0 (by norm_num)
      (sumSquares (model rest) rows 2048 witnessState) r j first (original_total rest rows r)
    exact read.trans (congrArg (Cell.mk .bf16) value)
  · have read := candidate_read (model rest) rows 2048 256 8 witnessState (r,j,PUnit.unit)
    have value := result_word rest Bool.true rows 2048 rfl
      (candidateTotals (model rest) rows 2048 256 8 witnessState) r j first (candidate_total rest rows r)
    exact read.trans (congrArg (Cell.mk .bf16) value)

theorem output_distinct : Cell.mk .bf16 (value16 (outputWord Bool.false)) ≠
    Cell.mk .bf16 (value16 (outputWord Bool.true)) := by
  intro equal
  have words := congrArg (fun c : Cell Carrier=>(Cell.read .bf16 c).1.bits.toNat) equal
  change 0x3fbe=0x3fbd at words
  omega

#axiomsClean reciprocal_word
#axiomsClean result_word
#axiomsClean execution
#axiomsClean output_cell
#axiomsClean output_distinct
end
end VeriTile.Triton.FP.ChunkedReduction
