import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Bench.Lemmas.MLA.ZeroWords

open VeriTile Triton FP

/-- Rotation of an all-zero input preserves zero magnitudes, but rounding and
the trigonometric signs can change the representation of zero. -/
def IsZero {f : Format} (x : Value f) : Prop :=
  ∃ sign : Bool, x = Value.zero f sign

private theorem decode_zero (f : Format) (negative : Bool) :
    (Value.zero f negative).decode = .finite negative 0 := by
  cases f <;> cases negative <;> kernel_decide

private theorem mul_bits {f : Format} (x : Value f) (sx sy : Bool) (a : Rat)
    (finite : x.decode = .finite sx a) :
    FP.mul .ieeeValue x (Value.zero f sy) = Value.zero f (sx != sy) ∧
      FP.mul .ieeeValue (Value.zero f sy) x = Value.zero f (sy != sx) := by
  have unchanged (y : Value f) : prepare .ieeeValue y = y := rfl
  simp only [FP.mul, unchanged, finite, decode_zero, Rat.mul_zero, Rat.zero_mul]
  constructor
  all_goals cases sx <;> cases sy <;> rfl

theorem mul_finite {f : Format} {x z : Value f} (zero : IsZero z)
    {sign : Bool} {magnitude : Rat} (finite : x.decode = .finite sign magnitude) :
    IsZero (FP.mul .ieeeValue x z) ∧ IsZero (FP.mul .ieeeValue z x) := by
  obtain ⟨zeroSign,rfl⟩ := zero
  exact ⟨⟨_,(mul_bits x sign zeroSign magnitude finite).1⟩,
    ⟨_,(mul_bits x sign zeroSign magnitude finite).2⟩⟩

theorem widen {x : Value .bf16} (zero : IsZero x) : IsZero (FP.cast .fp32 .ieeeValue x) := by
  obtain ⟨sign,rfl⟩ := zero
  exact ⟨sign,by cases sign <;> kernel_decide⟩

theorem negate {f : Format} {x : Value f} (zero : IsZero x) : IsZero x.neg := by
  obtain ⟨sign,rfl⟩ := zero
  exact ⟨!sign,by cases f <;> cases sign <;> kernel_decide⟩

theorem add {f : Format} {x y : Value f} (left : IsZero x) (right : IsZero y) :
    IsZero (FP.add .ieeeValue x y) := by
  obtain ⟨sx,rfl⟩ := left
  obtain ⟨sy,rfl⟩ := right
  exact ⟨sx && sy,by cases f <;> cases sx <;> cases sy <;> kernel_decide⟩

theorem subtract {f : Format} {x y : Value f} (left : IsZero x) (right : IsZero y) :
    IsZero (FP.sub .ieeeValue x y) :=
  add left (negate right)

theorem fp32_product {x y : Value .fp32} (left : IsZero x) (right : IsZero y) :
    IsZero (FP.mul .ieeeValue x y) := by
  obtain ⟨sx,rfl⟩ := left
  exact (mul_finite right (decode_zero .fp32 sx)).1

theorem fp32_accumulate {x : Value .fp32} (zero : IsZero x) :
    FP.add .ieeeValue (Value.zero .fp32) x = Value.zero .fp32 := by
  obtain ⟨sign,rfl⟩ := zero
  cases sign <;> kernel_decide

#axiomsClean decode_zero
#axiomsClean mul_bits
#axiomsClean mul_finite
#axiomsClean widen
#axiomsClean negate
#axiomsClean add
#axiomsClean subtract
#axiomsClean fp32_product
#axiomsClean fp32_accumulate

end VeriTile.Bench.Lemmas.MLA.ZeroWords
