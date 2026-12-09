import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtBlockFormula

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false

def resultState (rest : Algebra Ext) (head block : Nat) (acc : Accumulator) (s : State Ext) : State Ext :=
  let M := profile rest
  let v : Values Ext .bf16 [16,128] := fun i =>
    (s.mem "v" ((head*64+(block*16+i.1.val))*128+i.2.1.val)).read .bf16
  let score := dot16 rest (OnExt.qValues s.mem 64 128 head) (blockKey s.mem head block)
  let scaled : Values Ext .real [64,16] := fun i =>
    M.binary p32 .real .mul (M.cast p32 .bf16 .real (M.cast p32 .fp32 .bf16 (score i)))
      (OnExt.scale M (dot16 rest) (dot16_available rest))
  let t0 := s.setReg "block" .nat [] (fun _=>block)
  let t1 := t0.setReg "key" .nat [16] (fun i=>block*16+i.1.val)
  let t2 := t1.setReg "k" .bf16 [128,16] (blockKey s.mem head block)
  let t3 := t2.setReg "v" .bf16 [16,128] v
  let t4 := t3.setReg "v" .real [16,128] (blockValue rest s.mem head block)
  let t5 := t4.setReg "s" .real [64,16] scaled
  let t6 := t5.setReg "s" .real [64,16] (blockLogits rest s.mem head block)
  let t7 := t6.setReg "newm" .real [64,1] (blockNextMax rest s.mem head block acc)
  let t8 := t7.setReg "alpha" .real [64,1] (blockAlpha rest s.mem head block acc)
  let t9 := t8.setReg "p" .real [64,16] (blockWeights rest s.mem head block acc)
  let t10 := t9.setReg "l" .real [64,1] (blockNextSum rest s.mem head block acc)
  let t11 := t10.setReg "acc" .real [64,128] (blockNextNumerator rest s.mem head block acc)
  let t12 := t11.setReg "m" .real [64,1] (blockNextMax rest s.mem head block acc)
  t12


theorem block_state_result (rest : Algebra Ext) (head block : Nat) (acc : Accumulator)
    (s : State Ext) (given : BlockRegisters rest head acc s) :
    run (profile rest) (blockBody 16 64 128) (s.setReg "block" .nat [] (fun _=>block))=
      some (resultState rest head block acc s) := by
  have oracle := dot16_available rest
  unfold OnExt.DotSupport at oracle
  simp [blockBody,candidateHead,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    given.setup.r,given.setup.j,given.setup.h,given.setup.scale,given.query,
    given.keyLane,given.kv,given.headIndex,given.maxValue,given.sumValue,given.numeratorValue,
    oracle,dot32_available,resultState,blockLogits,blockKey,blockValue,blockNextMax,blockAlpha,
    blockWeights,blockNextSum,blockNextNumerator,p32,TileShape.insertAxisIndex,ofFloat,toFloat,
    show (0.0:ℝ)=0 by norm_num] <;> rfl

theorem block_exact_state (rest : Algebra Ext) (head block : Nat) (acc : Accumulator)
    (s : State Ext) (given : BlockRegisters rest head acc s) :
    (blockStage rest head block acc s given).val=resultState rest head block acc s :=
  Option.some.inj ((blockStage rest head block acc s given).property.symm.trans
    (block_state_result rest head block acc s given))

end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
