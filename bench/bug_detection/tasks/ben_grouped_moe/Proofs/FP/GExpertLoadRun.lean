import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertModel
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GBase

namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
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

def expertLoad (rest : Algebra Ext) (token slot expert : Nat) (s : State Ext) (ready : Dispatch s token slot expert) :
    {t : State Ext // run (profile rest) expertLoadCode (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertLoadCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.tokenIndex,ready.axes.hidden,ready.axes.intermediate,ready.index,read_word,store,State.scatter_regs]
  rfl

theorem load_memory (rest : Algebra Ext) (token slot expert : Nat) (s : State Ext) (ready : Dispatch s token slot expert) :
    (expertLoad rest token slot expert s ready).val.mem=s.mem := rfl

theorem loaded_registers (rest : Algebra Ext) (token slot expert : Nat) (s : State Ext) (ready : Dispatch s token slot expert) :
    ExpertInputs (expertLoad rest token slot expert s ready).val token slot expert := by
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
end VeriTile.Triton.FP.GroupedMoE.OnG
