import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtStages

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

theorem head_init_safe (rest : Algebra Ext) (head : Nat) (validHead : head<16)
    (bounds : RegionName → Nat) (hq : 131072≤bounds "q") (s : State Ext) (setup : ready rest s) :
    Safety.traceSafeList (profile rest) bounds (headInit 16 64 128) (s.setReg "head" .nat [] (fun _=>head)) := by
  simp [headInit,candidateHead,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,Nat.div_one,
    setup.r,setup.j,setup.h,setup.scale]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro r j; refine Nat.lt_of_lt_of_le ?_ hq; change (head*64+r.val)*128+j.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | (intro r j tail; cases tail; refine Nat.lt_of_lt_of_le ?_ hq; change (head*64+r.val)*128+j.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | trace_state

theorem block_safe (rest : Algebra Ext) (head : Nat) (validHead : head<16)
    (bounds : RegionName → Nat) (block : Nat) (inside : block<4)
    (hk : 131072≤bounds "k") (hv : 131072≤bounds "v") (s : State Ext) (acc : Accumulator) (given : BlockRegisters rest head acc s) :
    Safety.traceSafeList (profile rest) bounds (blockBody 16 64 128) (s.setReg "block" .nat [] (fun _=>block)) := by
  have oracle := dot16_available rest
  unfold VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt.DotSupport at oracle
  simp [blockBody,candidateHead,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,Nat.div_one,
    given.setup.r,given.setup.j,given.setup.h,given.setup.scale,given.query,given.keyLane,given.kv,
    given.headIndex,given.maxValue,given.sumValue,given.numeratorValue,oracle,dot32_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro r j; refine Nat.lt_of_lt_of_le ?_ hk; change (head*64+(block*16+j.val))*128+r.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | (intro r j tail; cases tail; refine Nat.lt_of_lt_of_le ?_ hk; change (head*64+(block*16+j.val))*128+r.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | (intro r j; refine Nat.lt_of_lt_of_le ?_ hv; change (head*64+(block*16+r.val))*128+j.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | (intro r j tail; cases tail; refine Nat.lt_of_lt_of_le ?_ hv; change (head*64+(block*16+r.val))*128+j.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | trace_state

theorem head_finish_safe (rest : Algebra Ext) (head : Nat) (validHead : head<16)
    (bounds : RegionName → Nat) (hy : 131072≤bounds "out") (s : State Ext) (acc : Accumulator) (given : BlockRegisters rest head acc s) :
    Safety.traceSafeList (profile rest) bounds (headFinish 16 64 128) s := by
  simp [headFinish,candidateHead,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,Nat.div_one,
    given.setup.r,given.setup.h,given.headIndex,given.sumValue,given.numeratorValue]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro r j; refine Nat.lt_of_lt_of_le ?_ hy; change (r.val*16+head)*128+j.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | (intro r j tail; cases tail; refine Nat.lt_of_lt_of_le ?_ hy; change (r.val*16+head)*128+j.val<131072; have hi := r.isLt; have hj := j.isLt; omega)
    | trace_state

end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
