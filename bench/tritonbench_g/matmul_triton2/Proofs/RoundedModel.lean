import bench.tritonbench_g.matmul_triton2.FPEquiv
import bench.tritonbench_g.matmul_triton2.Proofs.LegacyFPEquiv
namespace VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001
noncomputable section
set_option maxHeartbeats 5000000
abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
def seed (r : Rounding) (plans : Plans) : Ext := (model r plans).literal (some .fp32) .real 0
def aValues (r : Rounding) (plans : Plans) (p : Core.Parameters) (s : State Ext)
    (block : Nat) (i : Core.AIndex p) : Ext :=
  (model r plans).fp32Load (if Core.row p s i.1 < p.rows ∧ i.2.1.val < Core.inner p-block*p.blockInner
    then (s.mem p.input (Core.aOffset p s block i)).read .real else seed r plans)
def bValues (r : Rounding) (plans : Plans) (p : Core.Parameters) (s : State Ext)
    (block : Nat) (i : Core.BIndex p) : Ext :=
  (model r plans).fp32Load (if i.1.val < Core.inner p-block*p.blockInner ∧ Core.column p s i.2.1 < p.columns
    then (s.mem p.weight (Core.bOffset p s block i)).read .real else seed r plans)
def accumulation (r : Rounding) (plans : Plans) (p : Core.Parameters) (s : State Ext) :
    Nat → Core.CIndex p → Ext
  | 0 => fun _=>seed r plans
  | block+1=>fun i=>
    (model r plans).binary (some .fp32) .real .add (accumulation r plans p s block i)
      (dotEntry r (some .fp32) ⟨r.apply (some .tf32) (some .fp32) .real,some .mma,some .mma,.real⟩ (plans.dots p.blockInner) none
        (fun t=>aValues r plans p s block (i.1,t,())) (fun t=>bValues r plans p s block (t,i.2.1,())))
def written (r : Rounding) (plans : Plans) (p : Core.Parameters) (initial : State Ext) : State Ext :=
  (TileShape.allIndices [p.blockRows,p.blockColumns]).foldl
    (fun t i => if Core.active p initial i then t.write p.output (Core.cOffset p initial i)
      (.mk .real (accumulation r plans p initial (Core.steps p) i)) else t) initial
end
end VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.RoundedFP
