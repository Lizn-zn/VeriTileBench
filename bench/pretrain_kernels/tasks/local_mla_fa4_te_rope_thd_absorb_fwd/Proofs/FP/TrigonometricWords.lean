import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Data.Finset.Max
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_te_rope_thd_absorb_fwd.TrigonometricWords

open VeriTile Triton FP

noncomputable section

-- This finite set ranges over the signed FP32 encodings of magnitudes up to 1.
-- Zero is available under either sign, including when rounded to BF16.
private abbrev Magnitude := Fin 0x3f800001

private def word (negative : Bool) (mag : Magnitude) : Value .fp32 :=
  Value.ofBits .fp32 (mag.val + if negative then 0x80000000 else 0)

private def finite (x : Value .fp32) : Prop :=
  x.toRat?.isSome = true ∧ (FP.cast .bf16 .ieeeValue x).toRat?.isSome = true

private def candidates (negative : Bool) : Finset Magnitude := by
  classical
  exact Finset.univ.filter (fun i => finite (word negative i))

private theorem member (negative : Bool) (i : Magnitude) :
    i ∈ candidates negative ↔ finite (word negative i) := by
  classical
  simp [candidates]

private theorem nonempty (negative : Bool) : (candidates negative).Nonempty := by
  refine ⟨0, (member negative 0).mpr ?_⟩
  unfold finite
  cases negative <;> kernel_decide

private noncomputable def negative (x : ℝ) : Bool := by
  classical
  exact decide (x < 0)

private def distance (x : ℝ) (i : Magnitude) : ℝ :=
  |x - ((word (negative x) i).toRat?.getD 0 : ℝ)|

private theorem choose_nearest (x : ℝ) :
    ∃ i ∈ candidates (negative x),
      (∀ j ∈ candidates (negative x), distance x i ≤ distance x j) ∧
      ∀ j ∈ candidates (negative x), distance x i = distance x j → i.val % 2 ≤ j.val % 2 := by
  classical
  let allowed := candidates (negative x)
  obtain ⟨first, firstMem, closest⟩ :=
    Finset.exists_min_image allowed (distance x) (nonempty (negative x))
  let tied := allowed.filter (fun i => distance x i = distance x first)
  have nonemptyTies : tied.Nonempty := ⟨first, Finset.mem_filter.mpr ⟨firstMem, rfl⟩⟩
  obtain ⟨chosen, chosenMem, even⟩ :=
    Finset.exists_min_image tied (fun i => i.val % 2) nonemptyTies
  obtain ⟨inAllowed, tiedWithFirst⟩ := Finset.mem_filter.mp chosenMem
  refine ⟨chosen, inAllowed, ?_, ?_⟩
  · intro i hi
    rw [tiedWithFirst]
    exact closest i hi
  · intro i hi equalDistance
    exact even i (Finset.mem_filter.mpr ⟨hi, equalDistance.symm.trans tiedWithFirst⟩)

/-- Round the exact trigonometric result among the FP32 encodings in its range.
If two encodings are equidistant, prefer an even trailing bit. -/
def encode (x : ℝ) : Value .fp32 :=
  word (negative x) (Classical.choose (choose_nearest x))

theorem finite_encode (x : ℝ) : finite (encode x) :=
  (member (negative x) _).mp (Classical.choose_spec (choose_nearest x)).1

/-- This profile uses the exact real sine or cosine of the decoded input. -/
def evaluate (trig : ℝ → ℝ) (x : Value .fp32) : Value .fp32 :=
  match x.toRat? with
  | some q => encode (trig (q : ℝ))
  | none => Value.qNaN .fp32

theorem finite_word (trig : ℝ → ℝ) {x : Value .fp32} {q : Rat} (input : x.toRat? = some q) :
    (evaluate trig x).toRat?.isSome = true := by
  rw [evaluate, input]
  exact (finite_encode (trig (q : ℝ))).1

private theorem decode_of_finite {f : Format} {x : Value f} (h : x.toRat?.isSome = true) :
    ∃ sign magnitude, x.decode = .finite sign magnitude := by
  unfold Value.toRat? at h
  cases answer : x.decode with
  | finite sign magnitude => exact ⟨sign, magnitude, rfl⟩
  | infinity sign => simp [answer] at h
  | nan sign signaling payload => simp [answer] at h

theorem finite_sincos (trig : ℝ → ℝ) {x : Value .fp32} {q : Rat} (input : x.toRat? = some q) :
    (∃ sign magnitude, (evaluate trig x).decode = .finite sign magnitude) ∧
    (∃ sign magnitude, (FP.cast .bf16 .ieeeValue (evaluate trig x)).decode = .finite sign magnitude) := by
  rw [evaluate, input]
  have finiteWord := finite_encode (trig (q : ℝ))
  exact ⟨decode_of_finite finiteWord.1, decode_of_finite finiteWord.2⟩

#axiomsClean choose_nearest
#axiomsClean finite_encode
#axiomsClean finite_word
#axiomsClean decode_of_finite
#axiomsClean finite_sincos

end
end VeriTile.Bench.PretrainKernels.local_mla_fa4_te_rope_thd_absorb_fwd.TrigonometricWords
