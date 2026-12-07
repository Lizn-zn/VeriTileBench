import bench.bug_detection.tasks.attn_fa_bf16_accum.Proofs.FP.ExtFormula
import bench.support.FP.Rounded.Model

namespace VeriTile.Triton.FP.AttentionBF16Accum.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile.Triton.FP.AttentionBF16Accum
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

abbrev Ready (rest : Bundle) (seq : Nat) :=
  OnExt.Ready rest.M rest.dot16 rest.ok16 seq width

structure ProbabilityRegisters (rest : Bundle) (seq : Nat) (s : State Ext) : Prop where
  setup : Ready rest seq s
  probabilities : s.regs .real [seq,seq] "p"=some (probabilities rest seq s.mem)

structure AccumulatorRegisters (rest : Bundle) (seq : Nat) (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) : Prop where
  setup : Ready rest seq s
  accumulator : s.regs .bf16 [seq,width] "acc"=some acc

structure ScoreRegisters (rest : Bundle) (seq : Nat) (s : State Ext) : Prop where
  setup : Ready rest seq s
  logits : s.regs .real [seq,seq] "s"=some (scores rest seq s.mem)

def frontCode (seq : Nat) := (scoresCode seq width).take 10
def probabilityCode (seq : Nat) := (scoresCode seq width).drop 10

theorem score_split (seq : Nat) : scoresCode seq width=frontCode seq++probabilityCode seq :=
  (List.take_append_drop 10 (scoresCode seq width)).symm

def frontStage (rest : Bundle) (seq : Nat) (s : State Ext) (ready : Ready rest seq s) :
    {t : State Ext // run rest.M (frontCode seq)
      (s.setReg "head" .nat [] (fun _=>0))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [frontCode,scoresCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    ready.r,ready.j,ready.h,ready.scale,rest.ok32,integralFloorDiv] <;> rfl

theorem front_memory (rest : Bundle) (seq : Nat) (s : State Ext) (ready : Ready rest seq s) :
    (frontStage rest seq s ready).val.mem=s.mem := by
  simp only [frontStage]

theorem front_registers (rest : Bundle) (seq : Nat) (s : State Ext) (ready : Ready rest seq s) :
    ScoreRegisters rest seq (frontStage rest seq s ready).val := by
  constructor
  · constructor <;> simp [frontStage,State.setReg,ready.r,ready.j,ready.h,ready.scale]
  · have zero : (0.0 : ℝ)=0 := by norm_num
    simp [frontStage,State.setReg,scores,scaledScores,qValues,kValues,
      scale,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,bop,zero]
    try simp only [qValues,kValues,zero]
    rfl <;> rfl

def probabilityStage (rest : Bundle) (seq : Nat) (positive : 0<seq) (s : State Ext)
    (ready : ScoreRegisters rest seq s) :
    {t : State Ext // run rest.M (probabilityCode seq) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [probabilityCode,scoresCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    ready.logits,positive] <;> rfl

theorem probability_memory (rest : Bundle) (seq : Nat) (positive : 0<seq) (s : State Ext)
    (ready : ScoreRegisters rest seq s) :
    (probabilityStage rest seq positive s ready).val.mem=s.mem := by
  simp only [probabilityStage]

theorem probability_registers (rest : Bundle) (seq : Nat) (positive : 0<seq) (s : State Ext)
    (ready : ScoreRegisters rest seq s) :
    ProbabilityRegisters rest seq (probabilityStage rest seq positive s ready).val := by
  constructor
  · constructor <;> simp [probabilityStage,State.setReg,ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale]
  · simp [probabilityStage,State.setReg,probabilities,exponentials,ofFloat,toFloat,
      Broadcast.leftIndex,Broadcast.rightIndex,bop]
    funext i
    rcases i with ⟨row,col,tail⟩
    cases tail
    simp only [bop,Function.comp_def,Broadcast.leftIndex,Broadcast.rightIndex]
    rfl <;> rfl

def scoresStage (rest : Bundle) (seq : Nat) (positive : 0<seq) (s : State Ext) (ready : Ready rest seq s) :
    {t : State Ext // run rest.M (scoresCode seq width)
      (s.setReg "head" .nat [] (fun _=>0))=some t} := by
  let mid := frontStage rest seq s ready
  let last := probabilityStage rest seq positive mid.val (front_registers rest seq s ready)
  refine ⟨last.val,?_⟩
  rw [score_split,run_append]
  exact (congrArg (fun x=>x.bind (run rest.M (probabilityCode seq))) mid.property).trans last.property

theorem scores_memory (rest : Bundle) (seq : Nat) (positive : 0<seq) (s : State Ext) (ready : Ready rest seq s) :
    (scoresStage rest seq positive s ready).val.mem=s.mem :=
  (probability_memory rest seq positive (frontStage rest seq s ready).val
    (front_registers rest seq s ready)).trans (front_memory rest seq s ready)

theorem scores_registers (rest : Bundle) (seq : Nat) (positive : 0<seq) (s : State Ext) (ready : Ready rest seq s) :
    ProbabilityRegisters rest seq (scoresStage rest seq positive s ready).val :=
  probability_registers rest seq positive (frontStage rest seq s ready).val (front_registers rest seq s ready)

def originalStage (rest : Bundle) (seq : Nat) (s : State Ext)
    (ready : ProbabilityRegisters rest seq s) :
    {t : State Ext // run rest.M (originalCode seq width) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    store,State.scatter_regs,ready.setup.r,ready.setup.j,ready.setup.h,ready.probabilities,rest.ok32] <;> rfl

def initStage (rest : Bundle) (seq : Nat) (s : State Ext)
    (ready : ProbabilityRegisters rest seq s) :
    {t : State Ext // run rest.M (candidateInit seq width) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateInit,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    store,State.scatter_regs,ready.setup.r,ready.setup.j,ready.setup.h,ready.probabilities] <;> rfl

theorem init_registers (rest : Bundle) (seq : Nat) (s : State Ext)
    (ready : ProbabilityRegisters rest seq s) :
    AccumulatorRegisters rest seq (initStage rest seq s ready).val (zeroAccumulator rest seq) := by
  constructor
  · constructor <;> simp [initStage,State.setReg,State.scatter_regs,ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale]
  · have zero : (0.0 : ℝ)=0 := by norm_num
    simp [initStage,zeroAccumulator,State.setReg,State.scatter_regs,ofFloat,toFloat,zero] <;> rfl

def keyStage (rest : Bundle) (seq key : Nat) (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) (ready : AccumulatorRegisters rest seq s acc) :
    {t : State Ext // run rest.M (keyCode seq width)
      (s.setReg "key" .nat [] (fun _=>key))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [keyCode,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    ready.setup.r,ready.setup.h,ready.accumulator] <;> rfl

theorem key_memory (rest : Bundle) (seq key : Nat) (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) (ready : AccumulatorRegisters rest seq s acc) :
    (keyStage rest seq key s acc ready).val.mem=s.mem := by
  simp only [keyStage]

theorem key_registers (rest : Bundle) (seq key : Nat) (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) (ready : AccumulatorRegisters rest seq s acc) :
    AccumulatorRegisters rest seq (keyStage rest seq key s acc ready).val
      (nextAccumulator rest seq s.mem key acc) := by
  constructor
  · constructor <;> simp [keyStage,State.setReg,ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale]
  · simp [keyStage,nextAccumulator,State.setReg,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,bop]

def finishStage (rest : Bundle) (seq : Nat) (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) (ready : AccumulatorRegisters rest seq s acc) :
    {t : State Ext // run rest.M (candidateFinish seq width) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateFinish,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    store,State.scatter_regs,ready.setup.r,ready.setup.h,ready.accumulator] <;> rfl

#axiomsClean scores_registers
#axiomsClean init_registers
#axiomsClean key_registers
end
end VeriTile.Triton.FP.AttentionBF16Accum.Ported
