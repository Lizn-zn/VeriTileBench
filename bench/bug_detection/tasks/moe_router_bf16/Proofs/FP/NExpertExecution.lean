import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertActivationRun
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

def expertDownCode := expertFinishCode.take 2
def expertWriteCode := expertFinishCode.drop 2

theorem finish_split : expertFinishCode=expertDownCode++expertWriteCode := rfl

def projectDown (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertActivated rest s token slot) :
    {t : State Ext // run (profile rest) expertDownCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertDownCode,expertFinishCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.axes.hidden,ready.axes.intermediate,ready.expertIndex,ready.activation,dot16_available] <;> rfl

theorem projected_register (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertActivated rest s token slot) :
    (projectDown rest token slot s ready).val.regs .bf16 [1,2048] "y"=some (expertValue rest s.mem token slot) := by
  simp [projectDown,State.setReg,expertValue,dotOutput,downInput,ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,bop] <;> rfl

def writeExpert (M : Algebra Ext) (token : Nat) (s : State Ext) (tile : Values Ext .bf16 [1,2048])
    (weight : Ext)
    (axisH : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (row : s.regs .nat [] "token"=some (fun _=>token))
    (weights : s.regs .bf16 [] "weight"=some (fun _=>weight))
    (output : s.regs .bf16 [1,2048] "y"=some tile) :
    {t : State Ext // run M expertWriteCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertWriteCode,expertFinishCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    axisH,row,weights,output,store,State.scatter_regs] <;> rfl

def finishExpert (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertActivated rest s token slot) :
    {t : State Ext // run (profile rest) expertFinishCode s=some t} := by
  let mid := projectDown rest token slot s ready
  have axisH : mid.val.regs .nat [2048] "h"=some (fun i=>i.1.val) := by
    simp [mid,projectDown,State.setReg,ready.axes.hidden]
  have row : mid.val.regs .nat [] "token"=some (fun _=>token) := by
    simp [mid,projectDown,State.setReg,ready.tokenIndex]
  have weights : mid.val.regs .bf16 [] "weight"=some (fun _=>(s.mem "route_prob" (token*6+slot)).read .bf16) := by
    simp [mid,projectDown,State.setReg,ready.routingWeight]
  let last := writeExpert (profile rest) token mid.val _ _ axisH row weights (projected_register rest token slot s ready)
  refine ⟨last.val,?_⟩
  rw [finish_split, run_append]
  exact (congrArg (fun result => result.bind (run (profile rest) expertWriteCode))
    mid.property).trans last.property

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
