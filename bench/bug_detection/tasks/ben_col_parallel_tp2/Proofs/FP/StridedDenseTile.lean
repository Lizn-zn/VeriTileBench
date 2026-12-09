import bench.support.FP.DenseTile

namespace VeriTile.Bench.BugDetection.Shared.StridedDenseTile
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 1200000
set_option maxRecDepth 12000

def address (cols stride base : Nat) {rows : Nat} (i : TileIndex [rows,cols]) : Nat :=
  i.1.val * stride + (i.2.1.val + base)

theorem address_injective (rows cols stride base : Nat) (fits : cols ≤ stride) :
    Function.Injective (address cols stride base (rows := rows)) := by
  intro i j eq
  have hi : i.2.1.val < stride := Nat.lt_of_lt_of_le i.2.1.isLt fits
  have hj : j.2.1.val < stride := Nat.lt_of_lt_of_le j.2.1.isLt fits
  have pos : 0 < stride := by omega
  change i.1.val * stride + (i.2.1.val + base) = j.1.val * stride + (j.2.1.val + base) at eq
  have unshifted : i.1.val * stride + i.2.1.val = j.1.val * stride + j.2.1.val := by omega
  have modPart (a b : Nat) (h : b < stride) :
      (a*stride+b)%stride = b := by
    rw [Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt h]
  have sameCol : i.2.1.val = j.2.1.val := by
    have hm := congrArg (fun x => x%stride) unshifted
    exact (modPart _ _ hi).symm.trans (hm.trans (modPart _ _ hj))
  have sameRow : i.1.val = j.1.val := by
    apply Nat.eq_of_mul_eq_mul_right pos
    omega
  cases i with | mk ir it =>
    cases it with | mk ic iu =>
      cases j with | mk jr jt =>
        cases jt with | mk jc ju =>
          have er : ir = jr := Fin.ext sameRow
          have ec : ic = jc := Fin.ext sameCol
          cases er; cases ec; cases iu; cases ju; rfl

theorem read {α : Type} (rows cols stride base : Nat) (fits : cols ≤ stride)
    (r : RegionName) (values : TileIndex [rows,cols] → Cell α) (s : State α)
    (i : TileIndex [rows,cols]) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (address cols stride base j) (values j)) s).mem
      r (address cols stride base i) = values i :=
  State.scatter_readback r _ values s i (address_injective rows cols stride base fits)

theorem frame {α : Type} (rows cols stride base : Nat)
    (r : RegionName) (values : TileIndex [rows,cols] → Cell α) (s : State α)
    (q : RegionName) (offset : Nat)
    (outside : q ≠ r ∨ ∀ i : TileIndex [rows,cols], address cols stride base i ≠ offset) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (address cols stride base j) (values j)) s).mem q offset = s.mem q offset := by
  apply State.scatter_frame
  rcases outside with h|h
  · exact Or.inl h
  · exact Or.inr fun i _ => Ne.symm (h i)


def index (rows cols stride base offset : Nat)
    (rowBound : offset / stride < rows) (low : base ≤ offset % stride)
    (high : offset % stride < base + cols) : TileIndex [rows,cols] :=
  (⟨offset/stride,rowBound⟩,⟨offset%stride-base,by omega⟩,PUnit.unit)

theorem address_index (rows cols stride base offset : Nat)
    (rowBound : offset / stride < rows) (low : base ≤ offset % stride)
    (high : offset % stride < base + cols) :
    address cols stride base (index rows cols stride base offset rowBound low high) = offset := by
  have h : (offset/stride)*stride+offset%stride = offset := by
    simpa only [Nat.mul_comm] using Nat.div_add_mod offset stride
  dsimp only [address,index]
  omega

theorem cell_at {α : Type} (rows cols stride base : Nat) (fits : cols ≤ stride)
    (r : RegionName) (values : TileIndex [rows,cols] → Cell α) (s : State α)
    (offset : Nat) (rowBound : offset/stride < rows)
    (low : base ≤ offset%stride) (high : offset%stride < base+cols) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (address cols stride base j) (values j)) s).mem r offset =
      values (index rows cols stride base offset rowBound low high) := by
  have h := read rows cols stride base fits r values s
    (index rows cols stride base offset rowBound low high)
  rw [address_index] at h
  exact h


theorem cell_at_explicit {α : Type} (rows cols stride base : Nat) (fits : cols ≤ stride)
    (r : RegionName) (values : TileIndex [rows,cols] → Cell α) (s : State α)
    (offset : Nat) (rowBound : offset/stride < rows)
    (low : base ≤ offset%stride) (high : offset%stride < base+cols) :
    ((TileShape.allIndices [rows,cols]).foldl
      (fun t j => t.write r (j.1.val*stride+(j.2.1.val+base)) (values j)) s).mem r offset =
      values (index rows cols stride base offset rowBound low high) := by
  simpa only [address] using cell_at rows cols stride base fits r values s offset rowBound low high

#axiomsClean cell_at_explicit
#axiomsClean address_injective
#axiomsClean read
#axiomsClean frame
#axiomsClean address_index
#axiomsClean cell_at
end
end VeriTile.Bench.BugDetection.Shared.StridedDenseTile

