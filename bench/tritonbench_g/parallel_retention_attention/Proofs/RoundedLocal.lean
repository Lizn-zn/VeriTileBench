import bench.tritonbench_g.parallel_retention_attention.Proofs.FusedKernel
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
open VeriTile Triton FP.Structural Kernel Fused RoundedExt
open VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages (ForwardConfig BackwardConfig)
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def set (n : RegName) (m k : Nat) (o : Op .real [m,k]) : ComputeStmt :=
  .assign .real [m,k] n (.compute (.alg .fp32 o))
def accum (n : RegName) (m k : Nat) (o : Op .real [m,k]) : ComputeStmt :=
  set n m k (.add .real (.consSame (.consSame .nil)) (.ref .real [m,k] n) o)

private theorem step_set (M : Algebra Ext) (n : RegName) (m k : Nat)
    (a : Op .real [m,k]) (s : State Ext) :
    step M (set n m k a) s =
      (evalOp M (some .fp32) a s).map (s.setReg n .real [m,k]) := by
  simp only [set,step,evalExpr,evalComputeOp]
  change (evalOp M (some .fp32) a s).bind (fun v=>some (s.setReg n .real [m,k] v)) = _
  cases h : evalOp M (some .fp32) a s <;> rfl

private theorem eval_add (M : Algebra Ext) (m k : Nat)
    (a b : Op .real [m,k]) (s : State Ext) :
    evalOp M (some .fp32) (.add .real (.consSame (.consSame .nil)) a b) s =
      (evalOp M (some .fp32) a s).bind fun u =>
        (evalOp M (some .fp32) b s).map fun v =>
          fun i => M.binary (some .fp32) .real .add (u i) (v i) := by
  rw [evalOp_unfold]
  simp only [numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex]
  cases ha : evalOp M (some .fp32) a s <;>
    cases hb : evalOp M (some .fp32) b s <;> rfl

theorem fuse_assignment (M : Algebra Ext) (n : RegName) (m k : Nat)
    (a b : Op .real [m,k]) (s : State Ext)
    (hb : ∀ v,evalOp M (some .fp32) b (s.setReg n .real [m,k] v)=evalOp M (some .fp32) b s) :
    run M [set n m k a,accum n m k b] s=
      run M [set n m k (.add .real (.consSame (.consSame .nil)) a b)] s := by
  simp only [run,step_set,eval_add]
  cases ha : evalOp M (some .fp32) a s with
  | none => rfl
  | some u =>
    simp only [Option.map_some,Option.bind_some,accum,step_set,eval_add]
    have hr : evalOp M (some .fp32) (.ref .real [m,k] n) (s.setReg n .real [m,k] u) = some u := by
      simp only [evalOp_unfold,State.setReg_same]
    simp only [bind,Option.bind,hr,hb]
    cases hc : evalOp M (some .fp32) b s <;> simp [hc,Fused.overwrite]

def firstMul (c : ForwardConfig) : Op .real [c.BTL,c.BV] :=
  .mul .real .scalarR (.ref .real [c.BTL,c.BV] "b_o")
    (.exp2 (.mul .real .nil (.ref .real [] "b_b") (.natToReal (.constNat c.BTS))))
def firstDot (c : ForwardConfig) : Op .real [c.BTL,c.BV] :=
  .dot (batch:=[]) (.castFloat .real .real (.ref .real [c.BTL,c.BTS] "b_s"))
    (.ref .real [c.BTS,c.BV] "b_v") {allowTF32:=some Bool.false}

def secondMul (c : BackwardConfig) : Op .real [c.BTL,c.BK] :=
  .mul .real .scalarR (.ref .real [c.BTL,c.BK] "b_dq") (.ref .real [] "d_b")
def secondDot (c : BackwardConfig) : Op .real [c.BTL,c.BK] :=
  .dot (batch:=[]) (.castFloat .real .real (.ref .real [c.BTL,c.BTS] "b_ds"))
    (.ref .real [c.BTS,c.BK] "b_k") {allowTF32:=some Bool.false}

theorem forward_local_run (M : Algebra Ext) (c : ForwardConfig) (s : State Ext) :
    run M (((loopBody (FPStages.forwardKernel c) 32).drop 3).take 2) s=
      run M (((loopBody (forward c) 32).drop 3).take 1) s := by
  change run M [set "b_o" c.BTL c.BV (firstMul c),accum "b_o" c.BTL c.BV (firstDot c)] s =
    run M [set "b_o" c.BTL c.BV (.add .real (.consSame (.consSame .nil)) (firstMul c) (firstDot c))] s
  apply fuse_assignment
  intro v
  simp [firstDot,evalOp_unfold,State.setReg_ne_name]

theorem query_local_run (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) (s : State Ext) :
    run M (((loopBody (FPQuery.source c dq) 36).drop 3).take 2) s=
      run M (((loopBody (query c dq) 36).drop 3).take 1) s := by
  change run M [set "b_dq" c.BTL c.BK (secondMul c),accum "b_dq" c.BTL c.BK (secondDot c)] s =
    run M [set "b_dq" c.BTL c.BK (.add .real (.consSame (.consSame .nil)) (secondMul c) (secondDot c))] s
  apply fuse_assignment
  intro v
  simp [secondDot,evalOp_unfold,State.setReg_ne_name]

theorem forward_local_safe (M : Algebra Ext) (c : ForwardConfig) (cap : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M cap (((loopBody (FPStages.forwardKernel c) 32).drop 3).take 2) s ↔
      Safety.traceSafeList M cap (((loopBody (forward c) 32).drop 3).take 1) s := by
  change Safety.traceSafeList M cap [set "b_o" c.BTL c.BV (firstMul c),accum "b_o" c.BTL c.BV (firstDot c)] s ↔
    Safety.traceSafeList M cap [set "b_o" c.BTL c.BV (.add .real (.consSame (.consSame .nil)) (firstMul c) (firstDot c))] s
  simp [set,accum,firstMul,firstDot,Safety.traceSafeList_cons,Safety.traceSafeList_nil,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

theorem query_local_safe (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) (cap : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M cap (((loopBody (FPQuery.source c dq) 36).drop 3).take 2) s ↔
      Safety.traceSafeList M cap (((loopBody (query c dq) 36).drop 3).take 1) s := by
  change Safety.traceSafeList M cap [set "b_dq" c.BTL c.BK (secondMul c),accum "b_dq" c.BTL c.BK (secondDot c)] s ↔
    Safety.traceSafeList M cap [set "b_dq" c.BTL c.BK (.add .real (.consSame (.consSame .nil)) (secondMul c) (secondDot c))] s
  simp [set,accum,secondMul,secondDot,Safety.traceSafeList_cons,Safety.traceSafeList_nil,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]

#axiomsClean forward_local_run
#axiomsClean query_local_run
#axiomsClean forward_local_safe
#axiomsClean query_local_safe
end
end VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
