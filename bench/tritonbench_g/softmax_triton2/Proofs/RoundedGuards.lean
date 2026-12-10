import bench.tritonbench_g.softmax_triton2.FPEquiv
import bench.support.FP.Rounded.Representable
namespace VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt GuardedReciprocal
open FP.Equational FP.ScalarArithmetic
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 20000

def model := RoundedKernelPair.backend
theorem numerator_grid (r : Rounding) (plans : Plans) (inp : RegionName) (ib ir ic n B : Nat) (s : State Ext) (j : TileIndex [B]) :
    gridOk r (SoftmaxTriton1.Rewrite.numeratorValue (model r plans) inp ib ir ic n B s j) := by
  exact exp_grid r _

theorem denominator_grid (r : Rounding) (plans : Plans) (inp : RegionName) (ib ir ic n B : Nat) (s : State Ext) :
    gridOk r (SoftmaxTriton1.Rewrite.denominatorValue (model r plans) inp ib ir ic n B s) := by
  unfold SoftmaxTriton1.Rewrite.denominatorValue
  exact tree_grid r plans _ (fun i=>numerator_grid r plans inp ib ir ic n B s _) _

#axiomsClean numerator_grid
#axiomsClean denominator_grid
end
end VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
