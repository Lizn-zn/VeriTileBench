import bench.bug_detection.tasks.attn_dropout_at_eval.Proofs.FP.ExtGenericFrames
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
theorem original_body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (head : Nat) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 32768≤bounds "q") (hk : 32768≤bounds "k") (hv : 32768≤bounds "v") (hkeep : 4096≤bounds "dropout_keep") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 16 128 initial) :
    Safety.traceSafeList rest bounds (body Bool.false 16 16 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  unfold DotSupport at supported
  simp [body,originalBody,originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,integralFloorDiv,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    change (head*16+i.val)*128+j.val < bounds "q"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+j.val)*128+i.val < bounds "k"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+i.val)*128+j.val < bounds "v"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (i.val*16+head)*128+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega
#axiomsClean original_body_safe
theorem candidate_body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (head : Nat) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 32768≤bounds "q") (hk : 32768≤bounds "k") (hv : 32768≤bounds "v") (hkeep : 4096≤bounds "dropout_keep") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 16 128 initial) :
    Safety.traceSafeList rest bounds (body Bool.true 16 16 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  unfold DotSupport at supported
  simp [body,candidateBody,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,integralFloorDiv,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_,?_⟩
  · intro i j
    change (head*16+i.val)*128+j.val < bounds "q"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+j.val)*128+i.val < bounds "k"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+i.val)*16+j.val < bounds "dropout_keep"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+i.val)*128+j.val < bounds "v"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (i.val*16+head)*128+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega
#axiomsClean candidate_body_safe
end
end VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph.OnExt
