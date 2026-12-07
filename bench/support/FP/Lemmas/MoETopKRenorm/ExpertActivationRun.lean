import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertLoadRun
import bench.support.FP.Lemmas.MoETopKRenorm.Shared
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 5500

attribute [local irreducible] dot16 List.finRange TileShape.allIndices

alias seq_run := VeriTile.Triton.FP.MoETopKRenorm.run_append_state

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 5500

attribute [local irreducible] dot16 List.finRange TileShape.allIndices

def expertDotsCode := expertActivationCode.take 2
def expertPointwiseCode := expertActivationCode.drop 2

theorem activation_split : expertActivationCode=expertDotsCode++expertPointwiseCode := rfl

def expertDots (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertInputs s token slot) :
    {t : State Carrier // run (profile rest) expertDotsCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertDotsCode,expertActivationCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.input,ready.gate,ready.up,dot16_available] <;> rfl

theorem gates_register (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertInputs s token slot) :
    (expertDots rest token slot s ready).val.regs .bf16 [1,640] "g"=
      some (dotOutput rest (tokenInput s.mem token) (gateInput s.mem "gate" slot)) := by
  simp [expertDots,State.setReg]
  rfl

theorem up_register (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertInputs s token slot) :
    (expertDots rest token slot s ready).val.regs .bf16 [1,640] "u"=
      some (dotOutput rest (tokenInput s.mem token) (gateInput s.mem "up" slot)) := by
  simp [expertDots,State.setReg]
  rfl

def expertPointwise (M : Algebra Carrier) (s : State Carrier) (g u : Values Carrier .bf16 [1,640])
    (hg : s.regs .bf16 [1,640] "g"=some g) (hu : s.regs .bf16 [1,640] "u"=some u) :
    {t : State Carrier // run M expertPointwiseCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [expertPointwiseCode,expertActivationCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    hg,hu] <;> rfl

def activateExperts (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertInputs s token slot) :
    {t : State Carrier // run (profile rest) expertActivationCode s=some t} := by
  let dots := expertDots rest token slot s ready
  let tail := expertPointwise (profile rest) dots.val _ _ (gates_register rest token slot s ready)
    (up_register rest token slot s ready)
  refine ⟨tail.val,?_⟩
  rw [activation_split]
  exact seq_run dots.property tail.property

theorem activation_memory (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertInputs s token slot) :
    (activateExperts rest token slot s ready).val.mem=s.mem := rfl

theorem activated_registers (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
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

#axiomsClean activated_registers

end
end VeriTile.Triton.FP.MoETopKRenorm

