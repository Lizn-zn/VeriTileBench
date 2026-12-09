import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertModel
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

def expertLoad (rest : Algebra Ext) (token slot : Nat) (s : State Ext) (ready : Dispatch s token slot) :
    {t : State Ext // run (profile rest) expertLoadCode (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertLoadCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.tokenIndex,ready.axes.hidden,ready.axes.intermediate,ready.index,read_word,store,State.scatter_regs]
  rfl

theorem load_memory (rest : Algebra Ext) (token slot : Nat) (s : State Ext) (ready : Dispatch s token slot) :
    (expertLoad rest token slot s ready).val.mem=s.mem := rfl

theorem loaded_registers (rest : Algebra Ext) (token slot : Nat) (s : State Ext) (ready : Dispatch s token slot) :
    ExpertInputs (expertLoad rest token slot s ready).val token slot := by
  constructor
  · constructor <;> simp [expertLoad,State.setReg,ready.axes.tokens,ready.axes.hidden,
      ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
  · simp [expertLoad,State.setReg,ready.tokenIndex]
  · simp [expertLoad,State.setReg]
  · simp [expertLoad,State.setReg]
  · simp [expertLoad,State.setReg,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [expertLoad,State.setReg,tokenInput,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [expertLoad,State.setReg,gateInput,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [expertLoad,State.setReg,gateInput,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
