import bench.tritonbench_g.batched_vecmat_mult.FPEquiv
import bench.tritonbench_g.batched_vecmat_mult.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BatchedVecmatMult
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
@[simp] theorem lit_zero (r : Rounding) (plans : Plans) (q : Option ComputeDType) (d : FloatDType) :
    (model r plans).literal q d 0 = .fin 0 := r.round_none_zero q d

theorem add_comm_actual (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) (a b : Ext) :
    (model r plans).binary p d .add a b = (model r plans).binary p d .add b a := by
  have e : a.add b=b.add a := by cases a <;> cases b <;> simp [Ext.add,add_comm]
  change r.apply none p d (a.add b)=r.apply none p d (b.add a)
  rw [e]

@[simp] theorem reduce_typed (r : Rounding) (plans : Plans) {shape : TileShape}
    (ax : Fin shape.length) (keep : Bool) (xs : Values Ext .fp32 shape) :
    (model r plans).reduceSumTyped (some .fp32) .fp32 ax keep xs =
      some (fun i=>treeSum r (some .fp32) .fp32 none (axisLanes shape ax keep xs i)
        (plans.sums (some .fp32) shape ax keep i).tree) := rfl

def row (p : Parameters) (s : State Ext) (i : Nat) := s.pids 0 * p.BM + i
def col (p : Parameters) (s : State Ext) (j : Nat) := s.pids 1 * p.BN + j
def outputOffset (p : Parameters) (s : State Ext) (i : TileIndex [p.BM,p.BN]) :=
  row p s i.1.val * p.N + col p s i.2.1.val
def aOffset (p : Parameters) (s : State Ext) (i c k : Nat) :=
  row p s i * p.K + (c*p.BK+k)
def bOffset (p : Parameters) (s : State Ext) (i j c k : Nat) :=
  row p s i*p.N*p.K + col p s j*p.K + (c*p.BK+k)

/-- Actual typed multiply, selected reduction tree, and widening cast. -/
def blockSum (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (c : Nat)
    (i : TileIndex [p.BM,p.BN]) : Ext :=
  let term := fun k : Fin p.BK => (model r plans).binary (some .fp32) .fp32 .mul
    ((s.mem p.A (aOffset p s i.1.val c k.val)).read .fp32)
    ((s.mem p.B (bOffset p s i.1.val i.2.1.val c k.val)).read .fp32)
  (model r plans).cast (some .fp32) .fp32 .real
    (treeSum r (some .fp32) .fp32 none term
      (plans.sums (some .fp32) [p.BN,p.BM,p.BK] (2:Fin 3) Bool.false (i.2.1,i.1,())).tree)

def accum (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) : Nat → TileIndex [p.BM,p.BN] → Ext
  | 0,_=>.fin 0
  | c+1,i=>(model r plans).binary none .real .add (accum r plans p s c i) (blockSum r plans p s c i)

def resultValue (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (i : TileIndex [p.BM,p.BN]) : Ext :=
  (model r plans).cast none .real .fp32 (accum r plans p s (p.K/p.BK) i)

structure Invariant (r : Rounding) (plans : Plans) (p : Parameters)
    (initial : State Ext) (c : Nat) (current : State Ext) : Prop where
  mi : current.regs .int [] "m_index" = some (fun _ => (initial.pids 0:Int))
  ni : current.regs .int [] "n_index" = some (fun _ => (initial.pids 1:Int))
  offsets : current.regs .int [p.BM,p.BN] "output_tile" = some (fun i => (outputOffset p initial i:Int))
  carry : current.regs .real [p.BM,p.BN] "vecmat" = some (accum r plans p initial c)
  blocks : current.regs .int [] "k_blocks" = some (fun _ => ((p.K / p.BK:Nat):Int))
  memory : current.mem = initial.mem

#axiomsClean lit_zero
#axiomsClean add_comm_actual
#axiomsClean reduce_typed
end
end VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
