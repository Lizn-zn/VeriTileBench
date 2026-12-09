import bench.tritonbench_g.bmm_optimized.Proofs.RoundedNumerics

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized Source Execution
noncomputable section
set_option maxHeartbeats 18000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

/-- Actual FP32 storage loads, followed by the actual separate dot/add. -/
def loadA (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (k : Nat) (i : AIndex p) : Ext :=
  (model r plans).fp32Load (aValue zeroScalar p s k i)
def loadB (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (k : Nat) (i : BIndex p) : Ext :=
  (model r plans).fp32Load (bValue zeroScalar p s k i)
theorem loadA_fun (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (k : Nat) :
    loadA r plans p s k = (fun i => (model r plans).fp32Load
      (if (p.divM=Bool.true ∨ row p s i.1<p.M) ∧ (p.divK=Bool.true ∨ Execution.inner p k i.2.1<p.K)
       then (s.mem p.A (aOffset p s k i)).read .real else .fin 0)) := rfl

theorem loadB_fun (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (k : Nat) :
    loadB r plans p s k = (fun i => (model r plans).fp32Load
      (if (p.divK=Bool.true ∨ Execution.inner p k i.1<p.K) ∧ (p.divN=Bool.true ∨ column p s i.2.1<p.N)
       then (s.mem p.B (bOffset p s k i)).read .real else .fin 0)) := rfl

def roundedDot (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : TileIndex [m,k] → Ext) (b : TileIndex [k,n] → Ext) : TileIndex [m,n] → Ext :=
  dotValues r (some .fp32) ⟨id,none,none,.real⟩ plans.dots [] a b none

theorem dot_supported (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : TileIndex [m,k] → Ext) (b : TileIndex [k,n] → Ext) :
    (model r plans).dotWithOptions (some .fp32) {allowTF32:=some Bool.false} (batch:=[]) a b =
      some (roundedDot r plans a b) := rfl

def roundedAccum (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) : Nat → CIndex p → Ext
  | 0 => fun _=>.fin 0
  | k+1 => fun i=>(model r plans).binary (some .fp32) .real .add
      (roundedAccum r plans p s k i) (roundedDot r plans (loadA r plans p s k) (loadB r plans p s k) i)

structure RoundedInvariant (r : Rounding) (plans : Plans) (p : Parameters)
    (initial : State Ext) (k : Nat) (current : State Ext) : Prop where
  memory : current.mem=initial.mem
  pids : current.pids=initial.pids
  numPids : current.numPids=initial.numPids
  maskM : p.divM=Bool.false → current.regs .bool [p.TM] "mask_m"=
    some (fun i=>decide (row p initial i.1<p.M))
  maskN : p.divN=Bool.false → current.regs .bool [p.TN] "mask_n"=
    some (fun i=>decide (column p initial i.1<p.N))
  offsk : current.regs .nat [p.TK] "offs_k"=some (fun i=>Execution.inner p k i.1)
  aptrs : current.regs .ptr [p.TM,p.TK] "a_ptrs"=some (fun i=>(p.A,aOffset p initial k i))
  bptrs : current.regs .ptr [p.TK,p.TN] "b_ptrs"=some (fun i=>(p.B,bOffset p initial k i))
  optrs : current.regs .ptr [p.TM,p.TN] "o_ptrs"=some (fun i=>(p.O,oOffset p initial i))
  iterations : current.regs .nat [] "num_iters"=some (fun _=>iterations p)
  acc : current.regs .real [p.TM,p.TN] "o"=some (roundedAccum r plans p initial k)

theorem prelude_invariant (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    RoundedInvariant r plans p s 0 (preludeResult zeroScalar p s) := by
  cases hm : p.divM <;> cases hn : p.divN <;> by_cases hg : p.GROUP=1
  all_goals constructor <;>
    simp [preludeResult,tailResult,gridResult,hm,hn,hg,roundedAccum,zeroScalar,Execution.inner]

theorem loop_register (r : Rounding) (plans : Plans) (p : Parameters)
    (initial current : State Ext) (k : Nat) (h : RoundedInvariant r plans p initial k current) :
    RoundedInvariant r plans p initial k (current.setReg "_" .nat [] (fun _=>k)) := by
  constructor <;> simp [h.memory,h.pids,h.numPids,h.offsk,h.aptrs,h.bptrs,h.optrs,h.iterations,h.acc]
  · exact h.maskM
  · exact h.maskN

def body_rounded_result (r : Rounding) (plans : Plans) (p : Parameters)
    (initial current : State Ext) (k : Nat) : State Ext :=
  let t := masksResult p initial current k
  let t := t.setReg "a" .real [p.TM,p.TK] (loadA r plans p initial k)
  let t := t.setReg "b" .real [p.TK,p.TN] (loadB r plans p initial k)
  let t := t.setReg "offs_k" .nat [p.TK] (fun i=>Execution.inner p (k+1) i.1)
  let t := t.setReg "a_ptrs" .ptr [p.TM,p.TK] (fun i=>(p.A,aOffset p initial (k+1) i))
  let t := t.setReg "b_ptrs" .ptr [p.TK,p.TN] (fun i=>(p.B,bOffset p initial (k+1) i))
  t.setReg "o" .real [p.TM,p.TN] (roundedAccum r plans p initial (k+1))

theorem body_rounded_execution (r : Rounding) (plans : Plans)
    (p : Parameters) (initial current : State Ext) (k : Nat)
    (h : RoundedInvariant r plans p initial k current) :
    FP.Structural.run (model r plans) (body p) current=some (body_rounded_result r plans p initial current k) := by
  have hz : (0.0 : ℝ)=0 := by norm_num
  have hm:=h.maskM
  have hn:=h.maskN
  cases dm : p.divM <;> cases dn : p.divN <;> cases dk : p.divK
  all_goals
    simp only [dm,dn,Bool.false_eq_true,false_implies,true_implies] at hm hn
    simp only [body,parts,kernel,bmm_kernel,bmm_kernel_quotient_remainderKernel,Bool.false_eq_true,Bool.true_eq,VeriTile.Triton.Source.dynamicRange?,ComputeKernel.surfaceBody,
      dm,dn,dk,Option.map,Option.getD,beq_self_eq_true,↓reduceIte]
    simp only [FP.Structural.run,FP.Structural.step]
    simp [body_rounded_result,masksResult,maskAResult,dm,dn,dk,
      FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,FP.Structural.store,numeric,FP.Structural.bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,
      ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,
      Option.bind,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,
      h.memory,h.aptrs,h.bptrs,h.offsk,h.acc,hm,hn,hz,loadA_fun,loadB_fun,zeroScalar,Execution.inner,roundedAccum,dot_supported,load_zero,literal_zero,
      aOffset,bOffset,Nat.add_mul,Nat.mul_add,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
    congr 2
    all_goals try simp [loadA_fun,loadB_fun,zeroScalar,dm,dn,dk,Execution.inner,aOffset,bOffset,Nat.add_mul,Nat.mul_add,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
    all_goals try rfl
    all_goals try (funext i; rcases i with ⟨i,j,⟨⟩⟩; rfl)
    all_goals
      funext i
      apply Prod.ext
      · rfl
      · omega

theorem body_rounded_invariant (r : Rounding) (plans : Plans) (p : Parameters)
    (initial current : State Ext) (k : Nat) (h : RoundedInvariant r plans p initial k current) :
    RoundedInvariant r plans p initial (k+1) (body_rounded_result r plans p initial current k) := by
  cases dm : p.divM <;> cases dn : p.divN <;> cases dk : p.divK
  all_goals constructor <;>
    simp [body_rounded_result,masksResult,maskAResult,dm,dn,dk,
      h.memory,h.pids,h.numPids,h.maskM,h.maskN,h.optrs,h.iterations]

#axiomsClean loadA_fun
#axiomsClean loadB_fun
#axiomsClean dot_supported
#axiomsClean prelude_invariant
#axiomsClean loop_register
#axiomsClean body_rounded_execution
#axiomsClean body_rounded_invariant
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
