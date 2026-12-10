import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedOrdering
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface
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

def actualOps (r : Rounding) (plans : Plans) : FPSuccess.Ops Ext where
  scalar := model r plans
  dot p {_} {_} {_} {_} a b := dotReal r plans p {} a b
  typedDot p l rgt out opts {batch} {_} {_} {_} a b := fun i =>
    match dotSpec r p out (decide ((format p l).prec=24 ∧ (format p rgt).prec=24)) {opts with outDType:=none} with
    | some spec => ofFloat out (dotValues r p spec plans.dots batch (fun j=>toFloat l (a j)) (fun j=>toFloat rgt (b j)) none i)
    | none => ofFloat out .nan

abbrev old (r : Rounding) (plans : Plans) := engine (actualOps r plans).algebra
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
