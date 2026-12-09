import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertLoadRun
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared

namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 5500
set_option linter.unusedVariables false


attribute [local irreducible] List.finRange TileShape.allIndices

def expertDotsCode := expertActivationCode.take 2
def expertPointwiseCode := expertActivationCode.drop 2

theorem activation_split : expertActivationCode=expertDotsCode++expertPointwiseCode := rfl

def expertDots (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    {t : State Ext // run (profile rest) expertDotsCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertDotsCode,expertActivationCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.input,ready.gate,ready.up,dot16_available] <;> rfl

theorem gates_register (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    (expertDots rest token slot s ready).val.regs .bf16 [1,640] "g"=
      some (dotOutput rest (tokenInput s.mem token) (gateInput s.mem "gate" slot)) := by
  simp [expertDots,State.setReg]
  rfl

theorem up_register (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    (expertDots rest token slot s ready).val.regs .bf16 [1,640] "u"=
      some (dotOutput rest (tokenInput s.mem token) (gateInput s.mem "up" slot)) := by
  simp [expertDots,State.setReg]
  rfl

def expertPointwise (M : Algebra Ext) (s : State Ext) (g u : Values Ext .bf16 [1,640])
    (hg : s.regs .bf16 [1,640] "g"=some g) (hu : s.regs .bf16 [1,640] "u"=some u) :
    {t : State Ext // run M expertPointwiseCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertPointwiseCode,expertActivationCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    hg,hu] <;> rfl

private alias seq_run := VeriTile.Triton.FP.MoETopKRenorm.OnExt.run_append_state

def activateExperts (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    {t : State Ext // run (profile rest) expertActivationCode s=some t} := by
  let dots := expertDots rest token slot s ready
  let tail := expertPointwise (profile rest) dots.val _ _ (gates_register rest token slot s ready)
    (up_register rest token slot s ready)
  refine ⟨tail.val,?_⟩
  rw [activation_split]
  exact seq_run dots.property tail.property

theorem activation_memory (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    (activateExperts rest token slot s ready).val.mem=s.mem := rfl

theorem activated_registers (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    ExpertActivated rest (activateExperts rest token slot s ready).val token slot := by
  constructor
  · constructor <;> simp [activateExperts,expertDots,expertPointwise,State.setReg,ready.axes.tokens,ready.axes.hidden,
      ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
  · simp [activateExperts,expertDots,expertPointwise,State.setReg,ready.tokenIndex]
  · simp [activateExperts,expertDots,expertPointwise,State.setReg,ready.expertIndex]
  · simp [activateExperts,expertDots,expertPointwise,State.setReg,ready.routingWeight]
  · simp [activateExperts,expertDots,expertPointwise,State.setReg,expertActivation,activationValue,siluValue,dotOutput,bop,
      ofFloat,toFloat,Function.comp_apply,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
