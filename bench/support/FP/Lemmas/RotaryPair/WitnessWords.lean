import bench.support.FP.Lemmas.RotaryPair.Safety
namespace VeriTile.Triton.FP.RotaryPair
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 14500
set_option maxHeartbeats 13000000

def bfZero := FP.Value.zero .bf16
def bfOne := FP.Value.ofBits .bf16 0x3f80
def bfTwoHalf := FP.Value.ofBits .bf16 0x4020
def singleZero := FP.Value.zero .fp32
def singleOne := FP.Value.ofBits .fp32 0x3f800000

theorem sf_mul (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (model rest).binary (some .fp32) .real .mul (.sf a) (.sf b) = .sf (FP.mul .ieeeValue a b) := rfl

theorem scalar_const_cast (rest : Algebra Carrier) (a : FP.Value .fp32) :
    (model rest).cast (some .fp64) .real .real (.sf a) = .df a.decode := rfl

theorem df_test (rest : Algebra Carrier) (op : Binary) (a b : FP.Decoded) (v : FP.Decoded)
    (h : operate64 op a b = some v) :
    (model rest).binary (some .fp64) .real op (.df a) (.df b) = .df v := by
  change ((operate64 op a b).map Carrier.df).getD
    (rest.binary (some .fp64) .real op (.df a) (.df b)) = _
  rw [h]
  rfl

theorem df_first : operate64 .mul (doubleRound (-2)) (FP.Value.zero .fp32).decode =
    some (doubleRound 0 Bool.true) := by decide +kernel

theorem df_scale128 : operate64 .div (doubleRound 0 Bool.true) (doubleRound 128) =
    some (doubleRound 0 Bool.true) := by decide +kernel

theorem df_scale32 : operate64 .div (doubleRound 0 Bool.true) (doubleRound 32) =
    some (doubleRound 0 Bool.true) := by decide +kernel

theorem df_unit : operate64 .pow (doubleRound 10000) (doubleRound 0 Bool.true) =
    some (doubleRound 1) := by decide +kernel

theorem sf_unit : toSingle (.df (doubleRound 1)) = FP.Value.ofBits .fp32 0x3f800000 := by decide +kernel

theorem zero_exponent_product (rest : Algebra Carrier) :
    (model rest).binary (some .fp64) .real .mul (lit (some .fp64) (-2))
      ((model rest).cast (some .fp64) .real .real ((model rest).fromNat (some .fp32) 0)) =
    .df (doubleRound 0 Bool.true) := by
  change (model rest).binary (some .fp64) .real .mul (.df (doubleRound (-2)))
    (.df (FP.round .fp32 .ieeeValue 0).decode) = _
  exact df_test rest _ _ _ _ df_first

def sfLiteral (n : Nat) := FP.round .fp32 .ieeeValue n

theorem from_nat (rest : Algebra Carrier) (n : Nat) :
    (model rest).fromNat (some .fp32) n = .sf (sfLiteral n) := by rfl

theorem sf_cast (rest : Algebra Carrier) (a : FP.Value .fp32) :
    (model rest).cast (some .fp32) .real .real (.sf a) = .sf a := rfl

theorem df_cast (rest : Algebra Carrier) (a : FP.Decoded) :
    (model rest).cast (some .fp32) .real .real (.df a) = .sf (toSingle (.df a)) := rfl

theorem narrow (rest : Algebra Carrier) (p : Option ComputeDType) (a : FP.Value .fp32) :
    (model rest).cast p .real .bf16 (.sf a) = .bf (FP.cast .bf16 .ieeeValue a) := rfl

theorem same_format (rest : Algebra Carrier) (p : Option ComputeDType) (a : FP.Value .bf16) :
    (model rest).cast p .bf16 .bf16 (.bf a) = .bf a := rfl

theorem widen (rest : Algebra Carrier) (a : FP.Value .bf16) :
    (model rest).cast (some .fp32) .bf16 .real (.bf a) = .sf (FP.cast .fp32 .ieeeValue a) := rfl

theorem zero_angle_product :
    FP.mul .ieeeValue (sfLiteral 0) singleOne = singleZero := by decide +kernel

theorem one_angle_product :
    FP.mul .ieeeValue (sfLiteral 1) singleOne = singleOne := by decide +kernel

theorem zero_roundtrip :
    FP.cast .fp32 .ieeeValue (FP.cast .bf16 .ieeeValue singleZero) = singleZero := by decide +kernel

theorem one_roundtrip :
    FP.cast .fp32 .ieeeValue (FP.cast .bf16 .ieeeValue singleOne) = singleOne := by decide +kernel

theorem bf_mul (rest : Algebra Carrier) (a b : FP.Value .bf16) :
    (model rest).binary none .bf16 .mul (.bf a) (.bf b) = .bf (FP.mul .ieeeValue a b) := rfl

theorem bf_add (rest : Algebra Carrier) (a b : FP.Value .bf16) :
    (model rest).binary none .bf16 .add (.bf a) (.bf b) = .bf (FP.add .ieeeValue a b) := rfl

theorem sf_add (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (model rest).binary (some .fp32) .real .add (.sf a) (.sf b) = .sf (FP.add .ieeeValue a b) := rfl

theorem bf_neg (rest : Algebra Carrier) (a : FP.Value .bf16) :
    (model rest).unary none (.neg .bf16) (.bf a) = .bf a.neg := rfl

theorem sf_neg (rest : Algebra Carrier) (a : FP.Value .fp32) :
    (model rest).unary (some .fp32) (.neg .real) (.sf a) = .sf a.neg := rfl

theorem cosine_one (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .cos (.sf singleOne) = .sf RotaryWords.cosineOne := by
  change ((trig Bool.true singleOne).map Carrier.sf).getD _ = _
  rw [show trig Bool.true singleOne = some RotaryWords.cosineOne by decide +kernel]
  rfl

theorem sine_one (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .sin (.sf singleOne) = .sf RotaryWords.sineOne := by
  change ((trig Bool.false singleOne).map Carrier.sf).getD _ = _
  rw [show trig Bool.false singleOne = some RotaryWords.sineOne by decide +kernel]
  rfl

theorem cosine_zero (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .cos (.sf singleZero) = .sf singleOne := by
  change ((trig Bool.true singleZero).map Carrier.sf).getD
    (rest.unary (some .fp32) .cos (.sf singleZero)) = _
  rw [show trig Bool.true singleZero = some singleOne by decide +kernel]
  rfl

theorem sine_zero (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .sin (.sf singleZero) = .sf singleZero := by
  change ((trig Bool.false singleZero).map Carrier.sf).getD
    (rest.unary (some .fp32) .sin (.sf singleZero)) = _
  rw [show trig Bool.false singleZero = some singleZero by decide +kernel]
  rfl

theorem literal_theta (rest : Algebra Carrier) :
    (model rest).literal (some .fp64) .real 10000.0 = lit (some .fp64) 10000 := by
  norm_num [model, integerLiteral]

theorem literal_multiplier (rest : Algebra Carrier) :
    (model rest).literal (some .fp64) .real (-2.0) = lit (some .fp64) (-2) := by
  norm_num [model, integerLiteral]

theorem literal_width (rest : Algebra Carrier) :
    (model rest).literal (some .fp64) .real 128.0 = lit (some .fp64) 128 := by
  norm_num [model, integerLiteral]

theorem literal_partial (rest : Algebra Carrier) :
    (model rest).literal (some .fp64) .real 32.0 = lit (some .fp64) 32 := by
  norm_num [model, integerLiteral]

theorem frequency_zero_channel (rest : Algebra Carrier) (v : Variant) (j : Nat)
    (first : channel v j = 0) :
    frequency (model rest) v j = .sf singleOne := by
  simp only [frequency, first, literal_theta, literal_multiplier]
  cases v <;> simp only [denominator, literal_width, literal_partial]
  all_goals
    rw [zero_exponent_product]
    simp only [lit, if_pos rfl, if_true, Int.cast_ofNat]
    first
    | rw [df_test rest .div _ _ _ df_scale128]
    | rw [df_test rest .div _ _ _ df_scale32]
    rw [df_test rest .pow _ _ _ df_unit, df_cast, sf_unit]
    decide +kernel

theorem phase_at_zero (rest : Algebra Carrier) (v : Variant) (sequence r j : Nat)
    (channelZero : channel v j = 0) (atZero : r % sequence + direction v = 0) :
    phase (model rest) v sequence r j = .sf singleZero := by
  simp only [phase, atZero, frequency_zero_channel rest v j channelZero]
  cases v <;> simp only [from_nat, sf_cast, sf_mul, zero_angle_product, narrow, widen, zero_roundtrip]

theorem phase_at_one (rest : Algebra Carrier) (v : Variant) (sequence r j : Nat)
    (channelZero : channel v j = 0) (atOne : r % sequence + direction v = 1) :
    phase (model rest) v sequence r j = .sf singleOne := by
  simp only [phase, atOne, frequency_zero_channel rest v j channelZero]
  cases v <;> simp only [from_nat, sf_cast, sf_mul, one_angle_product, narrow, widen, one_roundtrip]

def sample (data : Nat → FP.Value .bf16) : State Carrier where
  mem := fun q off => if q="q" then Cell.mk .bf16 (.bf (data off)) else Cell.mk .bf16 zero
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem input_sample (data : Nat → FP.Value .bf16) (r j : Nat) :
    inputAt (sample data) r j = .bf (data (r*128+j)) := by
  simp [inputAt, sample, Cell.read]

def widenData (off : Nat) : FP.Value .bf16 := if off=128 then bfTwoHalf else bfZero
def shiftedData (off : Nat) : FP.Value .bf16 := if off=0 then bfOne else bfZero
def partnerData (off : Nat) : FP.Value .bf16 := if off=192 then bfOne else bfZero

theorem rotated_narrow (rest : Algebra Carrier) (sequence : Nat) (seq : 1 < sequence) :
    scalarResult (model rest) .reference sequence (sample widenData) 1 0 =
      .bf (FP.Value.ofBits .bf16 0x3fac) := by
  have theta := phase_at_one rest .reference sequence 1 0 (by decide)
    (by simp [direction, Nat.mod_eq_of_lt seq])
  simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
    rotationPeer, input_sample, widenData, ↓reduceIte, decide_eq_true_eq]
  norm_num
  simp only [cosine_one, sine_one, narrow, same_format, bf_neg, bf_mul, bf_add]
  congr 1
  decide +kernel

theorem rotated_wide (rest : Algebra Carrier) (v : Variant) (selection : v=.widened ∨ v=.bfAngle)
    (sequence : Nat) (seq : 1 < sequence) :
    scalarResult (model rest) v sequence (sample widenData) 1 0 =
      .bf (FP.Value.ofBits .bf16 0x3fad) := by
  have pos (v : Variant) := phase_at_one rest v sequence 1 0
  rcases selection with rfl | rfl
  · have theta := pos .widened (by decide) (by simp [direction, Nat.mod_eq_of_lt seq])
    simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth, rotationPeer, input_sample, widenData]
    norm_num
    simp only [cosine_one, sine_one, widen, sf_neg, sf_cast, sf_mul, sf_add, narrow]
    congr 1
    decide +kernel
  · have theta := pos .bfAngle (by decide) (by simp [direction, Nat.mod_eq_of_lt seq])
    simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
      rotationPeer, input_sample, widenData, ↓reduceIte, decide_eq_true_eq]
    norm_num
    simp only [cosine_one, sine_one, widen, sf_neg, sf_cast, sf_mul, sf_add, narrow]
    congr 1
    decide +kernel

theorem unshifted (rest : Algebra Carrier) (sequence : Nat) :
    scalarResult (model rest) .reference sequence (sample shiftedData) 0 0 = .bf bfOne := by
  have theta := phase_at_zero rest .reference sequence 0 0 (by decide) (by simp [direction])
  simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
    rotationPeer, input_sample, shiftedData, ↓reduceIte, decide_eq_true_eq]
  norm_num
  simp only [cosine_zero, sine_zero, narrow, same_format, bf_neg, bf_mul, bf_add]
  congr 1
  decide +kernel

theorem shifted (rest : Algebra Carrier) (sequence : Nat) :
    scalarResult (model rest) .shifted sequence (sample shiftedData) 0 0 =
      .bf (FP.Value.ofBits .bf16 0x3f0a) := by
  have theta := phase_at_one rest .shifted sequence 0 0 (by decide) (by simp [direction])
  simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
    rotationPeer, input_sample, shiftedData, ↓reduceIte, decide_eq_true_eq]
  norm_num
  simp only [cosine_one, sine_one, narrow, same_format, bf_neg, bf_mul, bf_add]
  congr 1
  decide +kernel

theorem split_half (rest : Algebra Carrier) (sequence : Nat) (seq : 1 < sequence) :
    scalarResult (model rest) .reference sequence (sample partnerData) 1 0 =
      .bf (FP.Value.ofBits .bf16 0xbf57) := by
  have theta := phase_at_one rest .reference sequence 1 0 (by decide)
    (by simp [direction, Nat.mod_eq_of_lt seq])
  simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
    rotationPeer, input_sample, partnerData, ↓reduceIte, decide_eq_true_eq]
  norm_num
  simp only [cosine_one, sine_one, narrow, same_format, bf_neg, bf_mul, bf_add]
  congr 1
  decide +kernel

theorem interleaved_partner (rest : Algebra Carrier) (sequence : Nat) (seq : 1 < sequence) :
    scalarResult (model rest) .interleaved sequence (sample partnerData) 1 0 = .bf bfZero := by
  have theta := phase_at_one rest .interleaved sequence 1 0 (by decide)
    (by simp [direction, Nat.mod_eq_of_lt seq])
  simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
    rotationPeer, input_sample, partnerData, ↓reduceIte, decide_eq_true_eq]
  norm_num
  simp only [cosine_one, sine_one, widen, sf_neg, sf_cast, sf_mul, sf_add, narrow]
  congr 1
  decide +kernel

theorem partial_passes_through (rest : Algebra Carrier) (sequence : Nat) :
    scalarResult (model rest) .partialWidth sequence (sample partnerData) 1 64 = .bf bfOne := by
  simp [scalarResult, activeWidth, input_sample, partnerData]

theorem full_rotation (rest : Algebra Carrier) (sequence : Nat) (seq : 1 < sequence) :
    scalarResult (model rest) .reference sequence (sample partnerData) 1 64 =
      .bf (FP.Value.ofBits .bf16 0x3f0a) := by
  have theta := phase_at_one rest .reference sequence 1 64 (by decide)
    (by simp [direction, Nat.mod_eq_of_lt seq])
  simp only [scalarResult, theta, rotateFirst, rotationHalf, activeWidth,
    rotationPeer, input_sample, partnerData, ↓reduceIte, decide_eq_true_eq]
  norm_num
  simp only [cosine_one, sine_one, narrow, same_format, bf_neg, bf_mul, bf_add]
  congr 1
  decide +kernel

#axiomsClean literal_theta
#axiomsClean literal_multiplier
#axiomsClean literal_width
#axiomsClean literal_partial
#axiomsClean frequency_zero_channel
#axiomsClean phase_at_zero
#axiomsClean phase_at_one
#axiomsClean input_sample
#axiomsClean rotated_narrow
#axiomsClean rotated_wide
#axiomsClean unshifted
#axiomsClean shifted
#axiomsClean split_half
#axiomsClean interleaved_partner
#axiomsClean partial_passes_through
#axiomsClean full_rotation
end
end VeriTile.Triton.FP.RotaryPair
