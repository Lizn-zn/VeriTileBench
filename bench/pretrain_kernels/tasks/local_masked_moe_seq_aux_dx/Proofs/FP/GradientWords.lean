import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_seq_aux_dx.GradientWitness

open VeriTile.Triton

set_option maxRecDepth 12000
set_option maxHeartbeats 4000000

def selectedSigmoid : List (FP.Value .fp32) :=
  [FP.Value.ofBits .fp32 0x3c9357d1, FP.Value.ofBits .fp32 0x2e3c239c,
    FP.Value.ofBits .fp32 0x2e26083c] ++
      List.replicate 13 (FP.Value.ofBits .fp32 0x28642328)

def perExpertCounts : List Nat := [5, 6, 1] ++ List.replicate 13 0

def zero : FP.Value .fp32 := FP.Value.ofBits .fp32 0
def one : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f800000

def lastSigmoid : List (FP.Value .fp32) :=
  [FP.Value.ofBits .fp32 0x2e3c239c, FP.Value.ofBits .fp32 0x3c9357d1,
    FP.Value.ofBits .fp32 0x3f000000] ++
      List.replicate 13 (FP.Value.ofBits .fp32 0x28642328)

def normalizationEpsilon : FP.Value .fp32 :=
  FP.round .fp32 .ieeeValue (1 / 100000000000000000000 : Rat)

def normalizer (row : List (FP.Value .fp32)) : FP.Value .fp32 :=
  FP.add .ieeeValue (row.foldl (FP.add .ieeeValue) zero) normalizationEpsilon

/-- Count the experts ahead of a lane using the source's NaN-aware comparison
and lower-index tie break. -/
def routeRank (scores : List (FP.Value .fp32)) (expert : Nat) : Nat :=
  let current := scores.getD expert zero
  (List.range 16).countP fun other =>
    let value := scores.getD other zero
    let better := (value.isNaN && !current.isNaN) ||
      (!value.isNaN && !current.isNaN && FP.lt .ieeeValue current value)
    let tied := (value.isNaN && current.isNaN) || FP.eq .ieeeValue value current
    better || (tied && decide (other < expert))

def routedExperts (row : List (FP.Value .fp32)) : List Nat :=
  let scores := row.map fun s => FP.div .ieeeValue s (normalizer row)
  (List.range 16).filter fun expert => decide (routeRank scores expert < 2)

theorem selected_routes : routedExperts selectedSigmoid = [0, 1] := by
  kernel_decide

theorem last_routes : routedExperts lastSigmoid = [1, 2] := by
  kernel_decide

theorem selected_counts :
    (List.range 16).map (fun expert => 5 * ((routedExperts selectedSigmoid).count expert) +
      (routedExperts lastSigmoid).count expert) = perExpertCounts := by
  rw [selected_routes, last_routes] <;> kernel_decide

def sequenceLengths : List Nat := [1, 3, 0, 6]

def sequenceExpertCount (sequence expert : Nat) : Nat :=
  (List.range 8).countP fun row =>
    let sigmoid := if sequence * 8 + row = 29 then lastSigmoid else selectedSigmoid
    decide (row < sequenceLengths.getD sequence 0) &&
      (routedExperts sigmoid).contains expert

theorem routed_row (row : Nat) :
    routedExperts (if row = 29 then lastSigmoid else selectedSigmoid) =
      if row = 29 then [1, 2] else [0, 1] := by
  by_cases last : row = 29 <;> simp [last, selected_routes, last_routes]

theorem sequence_routing_totals :
    (List.range 4).map (fun sequence =>
      ((List.range 16).map (sequenceExpertCount sequence)).foldl (· + ·) 0) =
      [2, 6, 0, 12] := by
  delta sequenceExpertCount
  simp only [routed_row] <;> kernel_decide

theorem last_sequence_counts :
    (List.range 16).map (sequenceExpertCount 3) = perExpertCounts := by
  delta sequenceExpertCount
  simp only [routed_row] <;> kernel_decide

def roundedCount (f : FP.Format) (n : Nat) : FP.Value f :=
  FP.round f .ieeeValue (n : Rat)

/-- Nearest-even rounding for the positive normal values used by the witness.
The exponent selects the spacing of their binary64 binade. -/
def roundNormal (exponent : Int) (value : Rat) : Rat :=
  let spacing := FP.pow2 exponent
  let scaled := value / spacing
  let significand := scaled.num.natAbs / scaled.den
  let remainder := scaled.num.natAbs % scaled.den
  let rounded := if 2 * remainder > scaled.den ||
        (2 * remainder == scaled.den && significand % 2 == 1)
      then significand + 1 else significand
  (rounded : Rat) * spacing

def originalCoefficient (count : Nat) : FP.Value .fp32 :=
  let inverse := roundNormal (-55) (1 / 6)
  let scaled := roundNormal (-52) (inverse * 8)
  let squared := FP.round .fp32 .ieeeValue (roundNormal (-52) (scaled * scaled))
  let perBatch := FP.div .ieeeValue one (roundedCount .fp32 4)
  let factor := FP.mul .ieeeValue perBatch (FP.round .fp32 .ieeeValue (13 / 800 : Rat))
  FP.mul .ieeeValue factor (FP.mul .ieeeValue (roundedCount .fp32 count) squared)

def candidateCoefficient (count : Nat) : FP.Value .fp32 :=
  let scale := FP.mul .ieeeValue one (FP.round .fp32 .ieeeValue (52 / 25 : Rat))
  let perBatch := FP.div .ieeeValue scale (roundedCount .fp32 4)
  let perToken := FP.div .ieeeValue perBatch (roundedCount .fp32 (2 * 6 ^ 2))
  FP.mul .ieeeValue perToken (roundedCount .fp32 count)

def firstGradient (coefficient : Nat → FP.Value .fp32) : FP.Value .bf16 :=
  let denominator := normalizer selectedSigmoid
  let contributions := (perExpertCounts.zip selectedSigmoid).map fun (count, s) =>
    FP.mul .ieeeValue (coefficient count).neg
      (FP.div .ieeeValue (FP.div .ieeeValue s denominator) denominator)
  let selected := selectedSigmoid.headD zero
  let direct := FP.div .ieeeValue (coefficient 5) denominator
  let gradient := FP.add .ieeeValue direct (contributions.foldl (FP.add .ieeeValue) zero)
  FP.cast .bf16 .ieeeValue
    (FP.mul .ieeeValue (FP.mul .ieeeValue gradient selected)
      (FP.sub .ieeeValue one selected))

theorem coefficient_words :
    originalCoefficient 5 = FP.Value.ofBits .fp32 0x3d13e93f ∧
    candidateCoefficient 5 = FP.Value.ofBits .fp32 0x3d13e93e := by
  kernel_decide

theorem binary64_spacing :
    (1 / 8 : Rat) ≤ 1 / 6 ∧ (1 / 6 : Rat) < 1 / 4 ∧
    1 ≤ roundNormal (-55) (1 / 6) * 8 ∧ roundNormal (-55) (1 / 6) * 8 < 2 ∧
    1 ≤ (roundNormal (-52) (roundNormal (-55) (1 / 6) * 8)) ^ 2 ∧
    (roundNormal (-52) (roundNormal (-55) (1 / 6) * 8)) ^ 2 < 2 := by
  kernel_decide

theorem gradient_words :
    firstGradient originalCoefficient = FP.Value.ofBits .bf16 0x0000 ∧
    firstGradient candidateCoefficient = FP.Value.ofBits .bf16 0x3191 := by
  kernel_decide

#axiomsClean coefficient_words
#axiomsClean binary64_spacing
#axiomsClean selected_routes
#axiomsClean last_routes
#axiomsClean selected_counts
#axiomsClean sequence_routing_totals
#axiomsClean last_sequence_counts
#axiomsClean gradient_words

end VeriTile.Bench.PretrainKernels.local_masked_moe_seq_aux_dx.GradientWitness
