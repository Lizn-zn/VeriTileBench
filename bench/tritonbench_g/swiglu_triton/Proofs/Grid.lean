import bench.tritonbench_g.swiglu_triton.Proofs.Tile
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IntCast.BitVec
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt

namespace VeriTile.Bench.Repairs.SwigluTriton.Grid
open VeriTile.Triton FP.Structural
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 20000


def Outside (backward : Bool) (rows cols block : Nat) (region : RegionName) (address : Nat) : Prop :=
  ∀ ch,enabled backward ch → region≠outputRegion ch ∨
    ∀ row col,row<rows → col<cols → address≠row*block+col

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.Repairs.SwigluTriton.Grid
