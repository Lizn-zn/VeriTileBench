import bench.tritonbench_g.triton_argmax.FPEquiv
import bench.tritonbench_g.triton_argmax.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
open VeriTile.Triton FP.Structural
open VeriTile.Bench.Repairs.TritonArgmax Source
open VeriTile.Bench.TritonBenchG.MatrixReduction
open RoundedExt
open JITDimension (arguments rangeBody body)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false


abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def loaded (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (M N K BM BN row inner cur : Nat)
    (i : Fin BM) (j : Fin BN) : Ext :=
  (model r plans).fp32Load (if row+i.val<M ∧ cur+j.val<N then (s.mem X ((row+i.val)*N*K+(cur+j.val)*K+inner)).read .real
  else .negInf)

def flag {n : Nat} (xs : Fin n → Ext) (j : Fin n) : Int := if (xs j).eq (xs j) = Bool.false then 1 else 0
def clean {n : Nat} (xs : Fin n → Ext) (j : Fin n) : Ext := if (xs j).eq (xs j) = Bool.false then .negInf else xs j

def selected {n : Nat} (positive : 0<n) (xs : Fin n → Ext) : Nat :=
  if 0 < (Finset.univ : Finset (Fin n)).sup' ⟨⟨0,positive⟩,Finset.mem_univ _⟩ (flag xs)
  then TileShape.leftmostIntArgMax (flag xs)
  else let lanes:=(List.finRange n).map (clean xs)
       let best:=pickFold Ext.maxNum .nan lanes
       (lanes.findIdx? (fun z=>z.eq best)).getD 0

def next (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (M N K BM BN row inner cur : Nat)
    (positive : 0<BN) (current : Fin BM → Ext × Nat) (i : Fin BM) : Ext × Nat :=
  let column := cur+selected positive (loaded r plans s X M N K BM BN row inner cur i)
  let value : Ext := (model r plans).fp32Load (if row+i.val<M ∧ column<N then
    (s.mem X ((row+i.val)*N*K+column*K+inner)).read .real else .negInf)
  if (current i).1.eq (current i).1 && (!value.eq value || (current i).1.lt value)
     then (value,column) else current i

def Ready (M N K BM row inner : Nat) (current : Fin BM → Ext × Nat) (s : State Ext) : Prop :=
  s.regs .int [] "M"=some (fun _ => (M : Int)) ∧
  s.regs .int [] "N"=some (fun _ => (N : Int)) ∧
  s.regs .int [] "K"=some (fun _ => (K : Int)) ∧
  s.regs .int [] "pid_k"=some (fun _ => (inner : Int)) ∧
  s.regs .int [BM] "m_offset"=some (fun i => ((row+i.1.val : Nat) : Int)) ∧
  s.regs .real [BM] "max_values"=some (fun i => (current i.1).1) ∧
  s.regs .int [BM] "argmax_values"=some (fun i => Int.ofNat (current i.1).2)

theorem body_run (r : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (O : Region .int)
    (M N K BM BN base row inner cur : Nat) (index64 : Bool) (positive : 0<BN)
    (current : Fin BM → Ext × Nat) (ready : Ready M N K BM row inner current s) :
    ∃ t, run (model r plans) (body X O BM BN index64)
      (s.setReg "start_n" .int [] (fun _ => (cur : Int)))=some t ∧
      t.mem=s.mem ∧ Ready M N K BM row inner (next r plans s X M N K BM BN row inner cur positive current) t := by
  obtain ⟨hM,hN,hK,hk,hm,hv,hi⟩ := ready
  simp [body,rangeBody,JITSource.argmax_kernel_repairedKernel,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,model,FP.ScalarReduction.algebra,algebraOf,hM,hN,hK,hk,hm,hv,hi,
    TileShape.axisDim,positive,Nat.ne_of_gt positive,TileShape.insertAxisIndex,TileShape.eraseAxis,
    ofFloat,toFloat,bop,numeric,numericLt,numericEq,natLt,TileShape.discreteMaximum,
    TileShape.discreteIntArgMax,selected,flag,clean,loaded,next,Ready,Rounding.apply,Option.bind, -Nat.cast_add, -Nat.cast_mul, ← Int.natCast_add, ← Int.natCast_mul]
  all_goals simp only [← apply_ite (fun n : Nat => (n : Int)), ← Int.natCast_add, Int.toNat_natCast]
  constructor <;> funext i
  all_goals dsimp only [flag,clean,loaded]
  all_goals simp only [apply_ite Prod.fst,apply_ite Prod.snd]
  all_goals simp [-Nat.cast_ite, -Nat.cast_add, -Nat.cast_mul, ← Int.natCast_add, ← Int.natCast_mul, ← apply_ite (fun n : Nat => (n : Int)), flag, clean, loaded]
  all_goals try simp only [flag,clean,loaded,model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Function.comp_def,Bool.not_eq_true]
  all_goals try simp [flag,clean,loaded,model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Function.comp_def,List.findIdx?_map]
  all_goals try delta flag clean loaded
  all_goals try simp only [model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Bool.not_eq_true]
  all_goals try rfl



#axiomsClean body_run
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
