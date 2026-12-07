import bench.support.FP.DenseRoundtrip

/-! Exact dense pointwise scratch execution. Readback and frame simplification
preserve the opaque arithmetic, storage loads, conversions and source order. -/
namespace VeriTile.Triton.FP.PointwiseScratch
open Structural DenseRoundtrip
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 12000000
set_option linter.unusedSimpArgs false

@[simp] theorem dense_at {α : Type} (n : Nat) (r : RegionName)
    (values : TileIndex [n] → Cell α) (s : State α) (offset : Nat) (h : offset < n) :
    ((TileShape.allIndices [n]).foldl (fun t j => t.write r j.1.val (values j)) s).mem r offset =
      values (⟨offset,h⟩,PUnit.unit) := dense_read n r values s ⟨offset,h⟩

@[simp] theorem dense_other {α : Type} (n : Nat) (r : RegionName)
    (values : TileIndex [n] → Cell α) (s : State α) (q : RegionName) (offset : Nat) (h : q ≠ r) :
    ((TileShape.allIndices [n]).foldl (fun t j => t.write r j.1.val (values j)) s).mem q offset =
      s.mem q offset := dense_frame n r values s q offset (Or.inl h)


end
end VeriTile.Triton.FP.PointwiseScratch
