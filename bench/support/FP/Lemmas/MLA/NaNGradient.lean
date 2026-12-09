import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Bench.Lemmas.MLA.NaNGradient

open VeriTile Triton FP

private abbrev nan := Value.qNaN .fp32

private theorem add_nan_left (x : Value .fp32) : FP.add .ieeeValue nan x = nan := by
  unfold FP.add
  cases (prepare .ieeeValue x).decode <;> rfl

private theorem add_nan_right (x : Value .fp32) : FP.add .ieeeValue x nan = nan := by
  unfold FP.add
  cases (prepare .ieeeValue x).decode <;> rfl

/-- A NaN normalizer makes the sink probability NaN even when the sink's
unnormalized weight is zero. -/
theorem nan_normalizer (weight : Value .fp32) : FP.div .ieeeValue weight nan = nan := by
  unfold FP.div
  cases (prepare .ieeeValue weight).decode <;> rfl

/-- The probability multiplies every softmax derivative, including the sink lane. -/
theorem nan_probability (grad correction : Value .fp32) :
    FP.mul .ieeeValue (FP.sub .ieeeValue grad correction) nan = nan := by
  unfold FP.mul
  cases (prepare .ieeeValue (FP.sub .ieeeValue grad correction)).decode <;> rfl

private theorem sum_from_trigger {α : Type} (add : α → α → α) (trigger : α)
    (left : ∀ x, add trigger x = trigger) (xs : List α) :
    xs.foldl add trigger = trigger := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons, left]
    exact ih

private theorem sum_with_trigger {α : Type} (add : α → α → α) (trigger : α)
    (left : ∀ x, add trigger x = trigger) (right : ∀ x, add x trigger = trigger)
    (xs : List α) (found : trigger ∈ xs) (initial : α) :
    xs.foldl add initial = trigger := by
  induction xs generalizing initial with
  | nil => exact (List.not_mem_nil found).elim
  | cons x xs ih =>
    rw [List.foldl_cons]
    rcases List.mem_cons.mp found with same | tail
    · subst x
      rw [right]
      exact sum_from_trigger add trigger left xs
    · exact ih tail _

theorem sum_with_nan (xs : List (Value .fp32)) (found : nan ∈ xs) (initial : Value .fp32) :
    xs.foldl (FP.add .ieeeValue) initial = nan :=
  sum_with_trigger (FP.add .ieeeValue) nan add_nan_left add_nan_right xs found initial

theorem bf16_sum_with_nan (xs : List (Value .bf16)) (found : Value.qNaN .bf16 ∈ xs)
    (initial : Value .bf16) :
    xs.foldl (FP.add .ieeeValue) initial = Value.qNaN .bf16 := by
  apply sum_with_trigger (FP.add .ieeeValue) (Value.qNaN .bf16) _ _ xs found initial
  · intro x
    unfold FP.add
    cases (prepare .ieeeValue x).decode <;> rfl
  · intro x
    unfold FP.add
    cases (prepare .ieeeValue x).decode <;> rfl

theorem narrowed : FP.cast .bf16 .ieeeValue nan = Value.qNaN .bf16 := by
  kernel_decide

theorem widened : FP.cast .fp32 .ieeeValue (Value.qNaN .bf16) = nan := by
  kernel_decide

#axiomsClean add_nan_left
#axiomsClean add_nan_right
#axiomsClean nan_normalizer
#axiomsClean nan_probability
#axiomsClean sum_from_trigger
#axiomsClean sum_with_trigger
#axiomsClean bf16_sum_with_nan
#axiomsClean sum_with_nan
#axiomsClean narrowed
#axiomsClean widened

end VeriTile.Bench.Lemmas.MLA.NaNGradient
