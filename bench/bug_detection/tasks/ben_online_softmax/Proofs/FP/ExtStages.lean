import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtModel

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

abbrev ready (rest : Algebra Ext) := OnExt.Ready (profile rest) (dot16 rest) (dot16_available rest) 64 128

structure Accumulator where
  max : Values Ext .real [64,1]
  sum : Values Ext .real [64,1]
  numerator : Values Ext .real [64,128]

structure BlockRegisters (rest : Algebra Ext) (head : Nat) (acc : Accumulator)
    (s : State Ext) : Prop where
  setup : ready rest s
  query : s.regs .bf16 [64,128] "q"=some (OnExt.qValues s.mem 64 128 head)
  keyLane : s.regs .nat [16] "kaxis"=some (fun i=>i.1.val)
  kv : s.regs .nat [] "kv"=some (fun _=>head)
  headIndex : s.regs .nat [] "head"=some (fun _=>head)
  maxValue : s.regs .real [64,1] "m"=some acc.max
  sumValue : s.regs .real [64,1] "l"=some acc.sum
  numeratorValue : s.regs .real [64,128] "acc"=some acc.numerator

def initialAccumulator (rest : Algebra Ext) : Accumulator where
  max := fun _=>(profile rest).negInf
  sum := fun _=>(profile rest).literal (some .fp32) .real 0
  numerator := fun _=>(profile rest).literal (some .fp32) .real 0

def initialStage (rest : Algebra Ext) (head : Nat) (s : State Ext) (setup : ready rest s) :
    {t : State Ext // run (profile rest) (headInit 16 64 128)
      (s.setReg "head" .nat [] (fun _=>head))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [headInit,candidateHead,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,Nat.div_one,
    setup.r,setup.j,setup.h,setup.scale] <;> rfl

def blockStage (rest : Algebra Ext) (head block : Nat) (acc : Accumulator)
    (s : State Ext) (initial : BlockRegisters rest head acc s) :
    {t : State Ext // run (profile rest) (blockBody 16 64 128)
      (s.setReg "block" .nat [] (fun _=>block))=some t} := by
  have oracle := dot16_available rest
  unfold OnExt.DotSupport at oracle
  refine ⟨?_,?_⟩
  swap
  simp [blockBody,candidateHead,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    initial.setup.r,initial.setup.j,initial.setup.h,initial.setup.scale,initial.query,
    initial.keyLane,initial.kv,initial.headIndex,initial.maxValue,initial.sumValue,initial.numeratorValue,
    oracle,dot32_available] <;> rfl

def finishStage (rest : Algebra Ext) (head : Nat) (acc : Accumulator)
    (s : State Ext) (initial : BlockRegisters rest head acc s) :
    {t : State Ext // run (profile rest) (headFinish 16 64 128) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [headFinish,candidateHead,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    store,State.scatter_regs,initial.setup.r,initial.setup.h,initial.headIndex,
    initial.sumValue,initial.numeratorValue] <;> rfl

end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
