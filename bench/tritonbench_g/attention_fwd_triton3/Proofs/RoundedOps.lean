import bench.tritonbench_g.attention_fwd_triton3.FPEquiv
import bench.tritonbench_g.attention_fwd_triton3.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton3
open Host
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 32000

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def dotReal (r : Rounding) (plans : Plans) (p : Option ComputeDType) (opts : DotOptions)
    {batch : TileShape} {m k n : Nat} (a : Values Ext .real (batch++[m,k]))
    (b : Values Ext .real (batch++[k,n])) : Values Ext .real (batch++[m,n]) :=
  match dotSpec r p .real (decide ((format p .real).prec=24)) opts with
  | some spec => dotValues r p spec plans.dots batch a b none
  | none => fun _=>.nan

def actualOps (r : Rounding) (plans : Plans) : Reference.Ops Ext where
  scalar := model r plans
  eq _ _ := Ext.eq
  dot p {_} {_} {_} {_} a b := dotReal r plans p {} a b
  dotOptions p o {_} {_} {_} {_} a b := dotReal r plans p o a b
  typedDot p l rgt out opts {batch} {_} {_} {_} a b := fun i =>
    match dotSpec r p out (decide ((format p l).prec=24 ∧ (format p rgt).prec=24)) {opts with outDType:=none} with
    | some spec => ofFloat out (dotValues r p spec plans.dots batch (fun j=>toFloat l (a j)) (fun j=>toFloat rgt (b j)) none i)
    | none => ofFloat out .nan
  typedSum p d {shape} ax keep xs := fun i =>
    ofFloat d (treeSum r p d none
      (fun k=>toFloat d (axisLanes shape ax keep xs i k)) (plans.sums p shape ax keep i).tree)
  typedMax _ d {shape} ax keep xs := fun i =>
    ofFloat d (pickFold Ext.maxNum .negInf ((List.finRange (TileShape.axisDim shape ax)).map
      fun k=>toFloat d (axisLanes shape ax keep xs i k)))

abbrev old (r : Rounding) (plans : Plans) := engine (actualOps r plans).algebra
end
end VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
