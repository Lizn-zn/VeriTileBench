import bench.support.FP.DenseTile
namespace VeriTile.Bench.Lemmas.GradNorm.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

/-- Same-format real-channel storage casts (the source FP64 view) preserve the stored value. All numerical
operations, casts across formats, FP32 loads, sqrt and reduction order remain
provided by the one shared primitive model. -/
def model {α : Type} (M : Algebra α) : Algebra α :=
  {M with cast := fun p src dst x => if src=.real ∧ dst=.real then x else M.cast p src dst x}

theorem cast64 {α : Type} (M : Algebra α) (p : Option ComputeDType) (x : α) :
    (model M).cast p .real .real x=x := by simp [model]
#axiomsClean cast64

/-- A singleton store at the constant address zero is a one-lane dense store. -/
theorem singleton_scatter_zero {α : Type} (region : RegionName)
    (values : TileIndex [1] → Cell α) (initial : State α) :
    (TileShape.allIndices [1]).foldl (fun state i => state.write region 0 (values i)) initial =
      (TileShape.allIndices [1]).foldl
        (fun state i => state.write region i.1.val (values i)) initial := by
  have singleton (i : TileIndex [1]) : i.1.val = 0 := by
    have bound := i.1.isLt
    omega
  simp only [singleton]

#axiomsClean singleton_scatter_zero

end
end VeriTile.Bench.Lemmas.GradNorm.SourceGraph
