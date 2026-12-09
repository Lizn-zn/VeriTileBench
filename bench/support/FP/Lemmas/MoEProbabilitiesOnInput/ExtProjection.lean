import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Rounded.Exact
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.StableTopK.Trace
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
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtLoads
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtWords
import bench.support.FP.Lemmas.MoETopKRenorm.Choice
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertAlgebra
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbability
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.MatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Probability
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.RouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.RouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.Score
import bench.support.FP.Lemmas.MoETopKRenorm.Shared
import bench.support.FP.Lemmas.MoETopKRenorm.SharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)

open VeriTile.Triton.FP.MoETopKRenorm (emptyLoop)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 7000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


attribute [local irreducible] List.finRange TileShape.allIndices

def castDot (M : Algebra Ext) (dot : DotOracle) {a b c : Nat}
    (x : Values Ext .bf16 [a,b]) (y : Values Ext .bf16 [b,c]) : Values Ext .bf16 [a,c] :=
  fun i => M.cast none .fp32 .bf16 (dot x y i)

def expertDotsState (M : Algebra Ext) (dot : DotOracle) (s : State Ext)
    (x : Values Ext .bf16 [1,2048]) (g u : Values Ext .bf16 [2048,640]) : State Ext :=
  (s.setReg "g" .bf16 [1,640] (castDot M dot x g)).setReg "u" .bf16 [1,640] (castDot M dot x u)

def expertPointwiseState (M : Algebra Ext) (s : State Ext)
    (g u : Values Ext .bf16 [1,640]) : State Ext :=
  (s.setReg "a" .bf16 [1,640] (fun i => siluWith M (g i))).setReg
    "act" .bf16 [1,640] (fun i => activationWith M (g i) (u i))

def projectDownState (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (slot : Nat)
    (act : Values Ext .bf16 [1,640]) : State Ext :=
  (s.setReg "wd" .bf16 [640,2048] (downInput s.mem slot)).setReg
    "y" .bf16 [1,2048] (castDot M dot act (downInput s.mem slot))

def gateTile (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    Values Ext .bf16 [1,640] :=
  castDot M dot (weightedInput M s token slot) (gateInput s.mem "gate" slot)

def upTile (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    Values Ext .bf16 [1,640] :=
  castDot M dot (weightedInput M s token slot) (gateInput s.mem "up" slot)

def inputActivation (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    Values Ext .bf16 [1,640] :=
  fun i=>activationWith M (gateTile M dot s token slot i) (upTile M dot s token slot i)

def inputDelta (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    Values Ext .bf16 [1,2048] :=
  castDot M dot (inputActivation M dot s token slot) (downInput s.mem slot)

def projected (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) : State Ext :=
  let mid := projectedInputs (picked M s token slot) slot
  expertDotsState M dot mid (weightedInput M s token slot) (gateInput s.mem "gate" slot) (gateInput s.mem "up" slot)

def activated (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) : State Ext :=
  expertPointwiseState M (projected M dot s token slot) (gateTile M dot s token slot) (upTile M dot s token slot)

def downState (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) : State Ext :=
  projectDownState M dot (activated M dot s token slot) slot (inputActivation M dot s token slot)

theorem activated_axes (M : Algebra Ext) (dot : DotOracle) (s : State Ext)
    (token slot : Nat) (ready : Axes s) : Axes (activated M dot s token slot) := by
  constructor <;> simp [activated,projected,expertPointwiseState,expertDotsState,projectedInputs,picked,State.setReg,
    ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]

theorem active_expert (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    (activated M dot s token slot).regs .nat [] "expert"=some (fun _=>slot) := rfl

theorem active_value (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    (activated M dot s token slot).regs .bf16 [1,640] "act"=some (inputActivation M dot s token slot) := rfl

end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.Reference
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 7000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


attribute [local irreducible] List.finRange TileShape.allIndices

theorem active_memory (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    (activated M dot s token slot).mem=s.mem := rfl

theorem run_activation (M : Algebra Ext) (dot : DotOracle) (ok : DotSupport M dot)
    (s : State Ext) (token slot : Nat) :
    run M activationCode (projectedInputs (picked M s token slot) slot)=some (activated M dot s token slot) := by
  have dots (p : Option ComputeDType) (x : Values Ext .bf16 [1,2048])
      (g : Values Ext .bf16 [2048,640]) :
      M.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) x g = some (dot x g) := ok p x g
  simp [activationCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
    Option.bind,Option.map,numeric,bop,ofFloat,toFloat,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,projectedInputs,picked,activated,projected,
    expertDotsState,expertPointwiseState,gateTile,upTile,castDot,siluWith,activationWith,dots]
  try rfl

theorem run_down (M : Algebra Ext) (dot : DotOracle) (ok : DotSupport M dot)
    (s : State Ext) (token slot : Nat) (ready : Axes s) :
    run M downCode (activated M dot s token slot)=some (downState M dot s token slot) := by
  have axes := activated_axes M dot s token slot ready
  have expert := active_expert M dot s token slot
  have act := active_value M dot s token slot
  have dots (p : Option ComputeDType) (x : Values Ext .bf16 [1,640])
      (g : Values Ext .bf16 [640,2048]) :
      M.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) x g = some (dot x g) := ok p x g
  simp [downCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
    Option.bind,Option.map,numeric,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,axes.hidden,axes.intermediate,expert,act,
    downState,projectDownState,castDot,downInput,dots]
  try rfl

theorem activation_safe (M : Algebra Ext) (b : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M b activationCode s := by
  apply safe_pure_list
  intro stmt member
  simp [activationCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,
    ComputeKernel.surfaceBody,List.mem_cons] at member
  rcases member with eq | eq | eq | eq <;> intro initial <;>
    simp [eq,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def]

theorem down_safe (M : Algebra Ext) (dot : DotOracle) (ok : DotSupport M dot)
    (b : RegionName → Nat) (s : State Ext) (token slot : Nat)
    (slotInside : slot<6) (hd : 167772160≤b "down") (ready : Axes s) :
    Safety.traceSafeList M b downCode (activated M dot s token slot) := by
  let a := activated M dot s token slot
  have ax := activated_axes M dot s token slot ready
  have expert := active_expert M dot s token slot
  have act := active_value M dot s token slot
  simp [downCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeMask,Safety.safeAddress,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ComputeDType.eraseDType,TileShape.axisDim,ax.hidden,ax.intermediate,expert,act]
  erw [ok p32 (inputActivation M dot s token slot) (downInput a.mem slot)]
  simp only [Option.bind,and_true]
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have z := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hd)


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

