import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.Lemmas.ColumnLocalDot
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 1200000
set_option maxRecDepth 12000

/-- Explicit ordered scalar dot interpretation. Each output cell has the same
left-to-right reduction regardless of the number of other output columns.
Primitive conversions, products and additions remain those of M. -/
def values {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (left right out : FloatDType) : (batch : TileShape) → {m k n : Nat} →
    Values α left.toTileDType (batch ++ [m,k]) →
    Values α right.toTileDType (batch ++ [k,n]) →
    Values α out.toTileDType (batch ++ [m,n])
  | [],_,k,_,a,b => fun (row,col,_) =>
      ofFloat out ((List.finRange k).foldl (fun acc t =>
        M.binary p out .add acc (M.binary p out .mul
          (M.cast p left out (toFloat left (a (row,t,PUnit.unit))))
          (M.cast p right out (toFloat right (b (t,col,PUnit.unit))))))
        (M.literal p out 0))
  | _::rest,_,_,_,a,b => fun (head,tail) =>
      values M p left right out rest (fun i => a (head,i)) (fun i => b (head,i)) tail

/-- Only the default BF16-to-FP32 dot selects this explicit software theory.
Other dtype/options combinations retain their original primitive capability.
This is not a native tensor-core conformance claim. -/
def model {α : Type} (M : Algebra α) : Algebra α :=
  { M with dotTyped := fun p left right out options {batch} {m} {k} {n} a b =>
      if left = .bf16 ∧ right = .bf16 ∧ out = .fp32 ∧ options = {} then
        some (values M (some .fp32) left right out batch a b)
      else M.dotTyped p left right out options a b }

theorem supported {α : Type} (M : Algebra α) (p : Option ComputeDType)
    {batch : TileShape} {m k n : Nat}
    (a : Values α .bf16 (batch ++ [m,k])) (b : Values α .bf16 (batch ++ [k,n])) :
    (model M).dotTyped p .bf16 .bf16 .fp32 {} a b =
      some (values M (some .fp32) .bf16 .bf16 .fp32 batch a b) := by
  simp [model]

/-- Identical scalar lanes imply identical dot output, even in differently
sized output tiles. No reassociation or numerical rule is used. -/
theorem cell_ext {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (left right out : FloatDType) {m₁ n₁ m₂ n₂ k : Nat}
    (a₁ : Values α left.toTileDType [m₁,k]) (b₁ : Values α right.toTileDType [k,n₁])
    (a₂ : Values α left.toTileDType [m₂,k]) (b₂ : Values α right.toTileDType [k,n₂])
    (row₁ : Fin m₁) (col₁ : Fin n₁) (row₂ : Fin m₂) (col₂ : Fin n₂)
    (sameLeft : ∀ t, a₁ (row₁,t,PUnit.unit) = a₂ (row₂,t,PUnit.unit))
    (sameRight : ∀ t, b₁ (t,col₁,PUnit.unit) = b₂ (t,col₂,PUnit.unit)) :
    values M p left right out [] a₁ b₁ (row₁,col₁,PUnit.unit) =
      values M p left right out [] a₂ b₂ (row₂,col₂,PUnit.unit) := by
  simp only [values]
  congr 2
  funext acc t
  rw [sameLeft t, sameRight t]

#axiomsClean supported
#axiomsClean cell_ext
end
end VeriTile.Bench.Lemmas.ColumnLocalDot
