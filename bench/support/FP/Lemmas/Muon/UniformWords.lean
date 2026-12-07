import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.MuonFusedUniform

open VeriTile Triton FP

set_option maxRecDepth 9000
set_option maxHeartbeats 4000000

abbrev from16 (bits : Nat) : Value .bf16 := Value.ofBits .bf16 bits
abbrev to16 (x : Value .fp32) : Value .bf16 := FP.cast .bf16 .ieeeValue x
abbrev to32 (x : Value .bf16) : Value .fp32 := FP.cast .fp32 .ieeeValue x
abbrev zero16 : Value .bf16 := Value.zero .bf16
abbrev zero32 : Value .fp32 := Value.zero .fp32

def gradient := from16 0x0008
def smooth := round .fp32 .ieeeValue (50000000000000044 / 1000000000000000000 : Rat)
def momentum := round .fp32 .ieeeValue (95 / 100 : Rat)
def epsilon := to16 (round .fp32 .ieeeValue (1 / 10000000 : Rat))
def growth := round .fp32 .ieeeValue (34445 / 10000 : Rat)
def updateScale := round .fp32 .ieeeValue (-3249615361854385 / 100000000000000000 : Rat)

def referenceFirst : Value .bf16 :=
  FP.add .ieeeValue zero16
    (FP.mul .ieeeValue (FP.sub .ieeeValue gradient zero16) (to16 smooth))

def referenceMomentum : Value .bf16 :=
  FP.add .ieeeValue gradient
    (FP.mul .ieeeValue (FP.sub .ieeeValue referenceFirst gradient) (to16 momentum))

def candidateFirst : Value .fp32 :=
  FP.fma .ieeeValue smooth (FP.sub .ieeeValue (to32 gradient) zero32) zero32

def complement : Value .fp32 :=
  FP.sub .ieeeValue (Value.ofBits .fp32 0x3f800000) momentum

def candidateMomentum : Value .bf16 :=
  to16 (FP.fma .ieeeValue complement.neg
    (FP.sub .ieeeValue candidateFirst (to32 gradient)) candidateFirst)

theorem first_words :
    referenceFirst = zero16 ∧
    candidateFirst = Value.ofBits .fp32 0x00006666 ∧
    complement = Value.ofBits .fp32 0x3d4cccd0 := by
  kernel_decide

theorem momentum_words :
    referenceMomentum = zero16 ∧ candidateMomentum = from16 0x0001 := by
  kernel_decide

theorem norm_words :
    FP.mul .ieeeValue referenceMomentum referenceMomentum = zero16 ∧
    FP.mul .ieeeValue candidateMomentum candidateMomentum = zero16 ∧
    FP.mul .ieeeValue (to32 candidateMomentum) (to32 candidateMomentum) = zero32 := by
  kernel_decide

def referenceStart : Value .bf16 :=
  to16 (FP.div .ieeeValue (to32 referenceMomentum) (to32 epsilon))

def candidateStart : Value .bf16 :=
  to16 (FP.div .ieeeValue (to32 candidateMomentum) (to32 epsilon))

theorem divided_words :
    referenceStart = zero16 ∧ candidateStart = from16 0x0898 := by
  kernel_decide

def grow (x : Value .bf16) : Value .bf16 :=
  to16 (FP.add .ieeeValue zero32 (to32 (FP.mul .ieeeValue x (to16 growth))))

def repeatGrowth : Nat → Value .bf16 → Value .bf16
  | 0, x => x
  | n + 1, x => grow (repeatGrowth n x)

theorem grow_zero : grow zero16 = zero16 := by
  kernel_decide

/-- All five square Gram products vanish before entering their reduction.
The same fact holds when the dot accumulates with a fused operation. -/
theorem gram_products (k : Fin 5) :
    let x := to32 (repeatGrowth k.val candidateStart)
    FP.mul .ieeeValue x x = zero32 ∧ FP.fma .ieeeValue x x zero32 = zero32 := by
  revert k
  kernel_decide

def referenceUpdate : Value .bf16 :=
  FP.add .ieeeValue zero16
    (FP.mul .ieeeValue (repeatGrowth 5 referenceStart) (to16 updateScale))

def candidateUpdate : Value .bf16 :=
  to16 (FP.fma .ieeeValue updateScale (to32 (repeatGrowth 5 candidateStart)) zero32)

theorem update_words :
    referenceUpdate = zero16 ∧ candidateUpdate = from16 0x8a95 ∧
    referenceUpdate ≠ candidateUpdate := by
  kernel_decide

#axiomsClean first_words
#axiomsClean momentum_words
#axiomsClean norm_words
#axiomsClean divided_words
#axiomsClean grow_zero
#axiomsClean gram_products
#axiomsClean update_words

end VeriTile.Triton.FP.MuonFusedUniform
