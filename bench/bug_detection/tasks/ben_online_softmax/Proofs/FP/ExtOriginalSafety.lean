import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalValues
import bench.support.FP.Lemmas.MaskFill.ExtGenericFrames

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

theorem original_head_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (head : Nat) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 131072≤bounds "q") (hk : 131072≤bounds "k") (hv : 131072≤bounds "v") (ho : 131072≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 64 128 initial) :
    Safety.traceSafeList rest bounds (body Bool.false 16 64 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  unfold DotSupport at supported
  simp [body,originalBody,originalSource,ComputeKernel.surfaceBody,OnExt.originalSource,Safety.traceSafeList,Safety.stepSafe,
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
    change (head*64+i.val)*128+j.val < bounds "q"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*64+j.val)*128+i.val < bounds "k"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*64+i.val)*128+j.val < bounds "v"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (i.val*16+head)*128+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega

theorem setup_safe (rest : Algebra Ext) (bounds : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList (profile rest) bounds (setupSource 64 128).surfaceBody s := by
  simp [setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

theorem setup_mem (rest : Algebra Ext) (s : State Ext) :
    (setupExecution (profile rest) (dot16 rest) (dot16_available rest) 64 128 s).val.mem=s.mem := by
  simp only [setupExecution]


end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
