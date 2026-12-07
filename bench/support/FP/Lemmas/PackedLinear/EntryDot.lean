import VeriTile.Triton.Float.Structural
import bench.support.FP.Rounded.Model
import VeriTile.Meta.StatementAudit

/-! A matrix product whose every entry is a fixed function `E p k` of one row of
the left operand and one column of the right operand. The number of other
output rows and columns does not enter. Every rounding that admits the table
computes its bf16 matrix products this way: the accumulation plan depends only
on the inner length `k`. -/
namespace VeriTile.Bench.Lemmas.EntryDot
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 1200000
set_option maxRecDepth 12000
set_option linter.unusedVariables false

/-- One entry from a row and a column, in the accumulation format. -/
abbrev Entry (α : Type) := Option ComputeDType → (k : Nat) → (Fin k → α) → (Fin k → α) → α

def values {α : Type} (E : Entry α) (p : Option ComputeDType)
    (left right out : FloatDType) : (batch : TileShape) → {m k n : Nat} →
    Values α left.toTileDType (batch ++ [m,k]) →
    Values α right.toTileDType (batch ++ [k,n]) →
    Values α out.toTileDType (batch ++ [m,n])
  | [],_,k,_,a,b => fun (row,col,_) =>
      ofFloat out (E p k (fun t => toFloat left (a (row,t,PUnit.unit)))
        (fun t => toFloat right (b (t,col,PUnit.unit))))
  | _::rest,_,_,_,a,b => fun (head,tail) =>
      values E p left right out rest (fun i => a (head,i)) (fun i => b (head,i)) tail

/-- The default bf16-to-fp32 product computed entrywise by `E`. -/
def model {α : Type} (M : Algebra α) (E : Entry α) : Algebra α :=
  { M with dotTyped := fun p left right out options {batch} {m} {k} {n} a b =>
      if left = .bf16 ∧ right = .bf16 ∧ out = .fp32 ∧ options = {} then
        some (values E p left right out batch a b)
      else M.dotTyped p left right out options a b }

/-- Identical scalar lanes give identical entries, whatever the tile sizes. -/
theorem cell_ext {α : Type} (E : Entry α) (p : Option ComputeDType)
    (left right out : FloatDType) {m₁ n₁ m₂ n₂ k : Nat}
    (a₁ : Values α left.toTileDType [m₁,k]) (b₁ : Values α right.toTileDType [k,n₁])
    (a₂ : Values α left.toTileDType [m₂,k]) (b₂ : Values α right.toTileDType [k,n₂])
    (row₁ : Fin m₁) (col₁ : Fin n₁) (row₂ : Fin m₂) (col₂ : Fin n₂)
    (sameLeft : ∀ t, a₁ (row₁,t,PUnit.unit) = a₂ (row₂,t,PUnit.unit))
    (sameRight : ∀ t, b₁ (t,col₁,PUnit.unit) = b₂ (t,col₂,PUnit.unit)) :
    values E p left right out [] a₁ b₁ (row₁,col₁,PUnit.unit) =
      values E p left right out [] a₂ b₂ (row₂,col₂,PUnit.unit) := by
  simp only [values]
  congr 2
  · funext t; rw [sameLeft t]
  · funext t; rw [sameRight t]

/-! ### The rounded model is entrywise -/
open VeriTile.Bench.RoundedExt

/-- How a rounding computes one bf16 product entry in fp32. -/
def roundedEntry (r : Rounding) (plans : Plans) : Entry Ext := fun p k x y =>
  dotEntry r p ⟨id, some .mma, some .mma, .fp32⟩ (plans.dots k) none x y

theorem rounded_values (r : Rounding) (plans : Plans) (p : Option ComputeDType) :
    (batch : TileShape) → {m k n : Nat} →
    (a : Values Ext FloatDType.bf16.toTileDType (batch ++ [m,k])) →
    (b : Values Ext FloatDType.bf16.toTileDType (batch ++ [k,n])) →
    (fun i => ofFloat .fp32 (dotValues r p ⟨id, some .mma, some .mma, .fp32⟩ plans.dots batch
        (fun j => toFloat .bf16 (a j)) (fun j => toFloat .bf16 (b j)) none i)) =
      values (roundedEntry r plans) p .bf16 .bf16 .fp32 batch a b
  | [], _, _, _, a, b => by
      funext i
      rcases i with ⟨row, col, u⟩
      cases u
      rfl
  | _ :: rest, _, _, _, a, b => by
      funext i
      rcases i with ⟨head, tail⟩
      have h := rounded_values r plans p rest (fun i => a (head,i)) (fun i => b (head,i))
      exact congrFun h tail

/-- The backend of every rounded launch already computes bf16 products entrywise. -/
theorem rounded_model (r : Rounding) (plans : Plans) :
    model (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) (roundedEntry r plans) =
      FP.ScalarReduction.algebra (algebraOf r plans) plans.sums := by
  unfold model
  conv_rhs => rw [show FP.ScalarReduction.algebra (algebraOf r plans) plans.sums =
    { FP.ScalarReduction.algebra (algebraOf r plans) plans.sums with } from rfl]
  congr 1
  funext p left right out options batch m k n a b
  split_ifs with h
  · obtain ⟨rfl, rfl, rfl, rfl⟩ := h
    show _ = (algebraOf r plans).dotTyped p .bf16 .bf16 .fp32 {} a b
    simp only [algebraOf, dotSpec, format]
    simp
    exact (rounded_values r plans p batch a b).symm
  · rfl

#axiomsClean cell_ext
#axiomsClean rounded_model
end
end VeriTile.Bench.Lemmas.EntryDot
