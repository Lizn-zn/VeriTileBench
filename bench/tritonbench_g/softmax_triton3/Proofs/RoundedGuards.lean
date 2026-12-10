import bench.tritonbench_g.softmax_triton3.FPEquiv
import bench.support.FP.Rounded.Representable
namespace VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 4000000

def model := RoundedKernelPair.backend

theorem numerator_grid (r : Rounding) (plans : Plans) (inp mask : RegionName) (stride n B : Nat) (hasMask : Bool)
    (s : State Ext) (i : TileIndex [B]) :
    gridOk r (Pair.numeratorValue (model r plans) inp mask stride n B hasMask s i) :=
  exp_grid r _

theorem denominator_grid (r : Rounding) (plans : Plans) (inp mask : RegionName) (stride n B : Nat)
    (hasMask : Bool) (s : State Ext) :
    gridOk r (Pair.denominatorValue (model r plans) inp mask stride n B hasMask s) := by
  unfold Pair.denominatorValue
  exact tree_grid r plans _ (fun i=>numerator_grid r plans inp mask stride n B hasMask s _) _

#axiomsClean numerator_grid
#axiomsClean denominator_grid
end
end VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
