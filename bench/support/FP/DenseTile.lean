import bench.support.FP.PointwiseScratch

namespace VeriTile.Triton.FP.DenseTile
open Structural
noncomputable section
set_option maxHeartbeats 1000000
set_option maxRecDepth 1000

theorem linearIndex_injective (shape : TileShape) :
    Function.Injective (TileShape.linearIndex shape) := by
  induction shape with
  | nil =>
    intro i j _
    cases i
    cases j
    rfl
  | cons n rest ih =>
    intro i j eq
    change i.1.val * TileShape.product rest + TileShape.linearIndex rest i.2 =
      j.1.val * TileShape.product rest + TileShape.linearIndex rest j.2 at eq
    have hi := TileShape.linearIndex_lt rest i.2
    have hj := TileShape.linearIndex_lt rest j.2
    have hp : 0 < TileShape.product rest := by omega
    have sameTail : TileShape.linearIndex rest i.2 = TileShape.linearIndex rest j.2 := by
      have extract (k lane : Nat) (inside : lane < TileShape.product rest) :
          (k * TileShape.product rest + lane) % TileShape.product rest = lane := by
        rw [Nat.add_mod]
        simp only [Nat.mul_mod_left, Nat.zero_add, Nat.mod_eq_of_lt inside]
      have h := congrArg (fun x => x % TileShape.product rest) eq
      exact (extract _ _ hi).symm.trans (h.trans (extract _ _ hj))
    have sameProduct : i.1.val * TileShape.product rest = j.1.val * TileShape.product rest := by
      exact Nat.add_right_cancel (eq.trans (by rw [sameTail]))
    have sameRow : i.1 = j.1 := Fin.ext (Nat.eq_of_mul_eq_mul_right hp sameProduct)
    exact Prod.ext sameRow (ih sameTail)

theorem read {α : Type} (shape : TileShape) (r : RegionName)
    (values : TileIndex shape → Cell α) (s : State α) (i : TileIndex shape) :
    ((TileShape.allIndices shape).foldl
      (fun t j => t.write r (TileShape.linearIndex shape j) (values j)) s).mem
        r (TileShape.linearIndex shape i) = values i :=
  State.scatter_readback r _ values s i (linearIndex_injective shape)

theorem frame {α : Type} (shape : TileShape) (r : RegionName)
    (values : TileIndex shape → Cell α) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ r ∨ TileShape.product shape ≤ offset) :
    ((TileShape.allIndices shape).foldl
      (fun t j => t.write r (TileShape.linearIndex shape j) (values j)) s).mem q offset =
        s.mem q offset := by
  apply State.scatter_frame
  rcases outside with h | h
  · exact Or.inl h
  · exact Or.inr fun i _ => by have bound := TileShape.linearIndex_lt shape i; omega

def matrixIndex (rows cols offset : Nat) (inside : offset < rows * cols) : TileIndex [rows,cols] :=
  have hc : 0 < cols := by
    by_contra h
    have zero : cols = 0 := by omega
    simp [zero] at inside
  (⟨offset / cols, (Nat.div_lt_iff_lt_mul hc).mpr inside⟩,
    ⟨offset % cols, Nat.mod_lt _ hc⟩, PUnit.unit)

theorem matrixIndex_offset (rows cols offset : Nat) (inside : offset < rows * cols) :
    TileShape.linearIndex [rows,cols] (matrixIndex rows cols offset inside) = offset := by
  simp only [matrixIndex, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  simpa only [Nat.mul_comm] using Nat.div_add_mod offset cols

theorem matrix_at {α : Type} (rows cols : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (offset : Nat)
    (inside : offset < rows * cols) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (TileShape.linearIndex [rows,cols] j) (values j)) s).mem
        r offset = values (matrixIndex rows cols offset inside) := by
  have h := read [rows,cols] r values s (matrixIndex rows cols offset inside)
  simpa only [matrixIndex_offset] using h

theorem matrix_at_explicit {α : Type} (rows cols : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (offset : Nat)
    (inside : offset < rows * cols) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (j.1.val * cols + j.2.1.val) (values j)) s).mem
        r offset = values (matrixIndex rows cols offset inside) := by
  simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
    matrix_at rows cols r values s offset inside

theorem matrix_frame {α : Type} (rows cols : Nat) (r : RegionName)
    (values : TileIndex [rows,cols] → Cell α) (s : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ r ∨ rows * cols ≤ offset) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (j.1.val * cols + j.2.1.val) (values j)) s).mem q offset =
        s.mem q offset := by
  have h : q ≠ r ∨ TileShape.product [rows,cols] ≤ offset := by
    simpa only [TileShape.product, Nat.mul_one] using outside
  simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
    frame [rows,cols] r values s q offset h

#axiomsClean linearIndex_injective
#axiomsClean read
#axiomsClean frame
#axiomsClean matrixIndex_offset
#axiomsClean matrix_at
#axiomsClean matrix_at_explicit
#axiomsClean matrix_frame
end
end VeriTile.Triton.FP.DenseTile
