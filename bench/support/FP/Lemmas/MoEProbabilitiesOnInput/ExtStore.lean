import bench.support.FP.SiluExpansion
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
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtProjection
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
set_option maxHeartbeats 6100000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def previousTile (s : State Ext) (token : Nat) : Values Ext .bf16 [1,2048] :=
  fun i => (s.mem "out" (expertOffset token i)).read .bf16

def combineTiles (M : Algebra Ext) (a b : Values Ext .bf16 [1,2048]) :
    Values Ext .bf16 [1,2048] :=
  fun i => M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add (a i) (b i))

def storeValues (M : Algebra Ext) (s : State Ext) (token : Nat)
    (delta : Values Ext .bf16 [1,2048]) : Values Ext .bf16 [1,2048] :=
  combineTiles M (previousTile s token) delta

def registersForStore (s : State Ext) (token : Nat)
    (new : Values Ext .bf16 [1,2048]) : State Ext :=
  (s.setReg "out" .bf16 [1,2048] (previousTile s token)).setReg "y" .bf16 [1,2048] new

theorem down_axes (M : Algebra Ext) (dot : DotOracle) (s : State Ext)
    (token slot : Nat) (ready : Axes s) : Axes (downState M dot s token slot) := by
  let fifth := activated_axes M dot s token slot ready
  constructor <;> simp [downState,projectDownState,State.setReg,fifth.tokens,fifth.hidden,
    fifth.experts,fifth.slots,fifth.intermediate]

theorem down_token (M : Algebra Ext) (dot : DotOracle) (s : State Ext)
    (token slot : Nat) (ready : s.regs .nat [] "token"=some (fun _=>token)) :
    (downState M dot s token slot).regs .nat [] "token"=some (fun _=>token) := by
  simp [downState,projectDownState,activated,projected,expertPointwiseState,expertDotsState,
    projectedInputs,picked,State.setReg,ready]

theorem down_delta (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    (downState M dot s token slot).regs .bf16 [1,2048] "y"=some (inputDelta M dot s token slot) := rfl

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
set_option maxHeartbeats 6100000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def writeRow (s : State Ext) (token : Nat) (vals : Values Ext .bf16 [1,2048]) : State Ext :=
  (TileShape.allIndices [1,2048]).foldl
    (fun t i=>t.write "out" (expertOffset token i) (Cell.mk .bf16 (vals i))) s

def stored (M : Algebra Ext) (s : State Ext) (token : Nat)
    (delta : Values Ext .bf16 [1,2048]) : State Ext :=
  let vals := storeValues M s token delta
  writeRow (registersForStore s token vals) token vals

theorem row_run (M : Algebra Ext) (s : State Ext) (token : Nat)
    (delta : Values Ext .bf16 [1,2048])
    (hh : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (ht : s.regs .nat [] "token"=some (fun _=>token))
    (hy : s.regs .bf16 [1,2048] "y"=some delta) :
    run M storeCode s=some (stored M s token delta) := by
  simp [storeCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType,TileShape.axisDim,
    hh,ht,hy,stored,writeRow,registersForStore,storeValues,previousTile,combineTiles,expertOffset,
    store,State.scatter_regs,toFloat,ofFloat,Function.comp_apply] <;> rfl

theorem row_safe (M : Algebra Ext) (s : State Ext) (token : Nat) (tokenInside : token<16)
    (b : RegionName → Nat) (bound : 32768≤b "out") (delta : Values Ext .bf16 [1,2048])
    (hh : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (ht : s.regs .nat [] "token"=some (fun _=>token))
    (hy : s.regs .bf16 [1,2048] "y"=some delta) :
    Safety.traceSafeList M b storeCode s := by
  simp [storeCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ComputeDType.eraseDType,TileShape.axisDim,hh,ht,hy,store,State.scatter_regs]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; have hi:=i.isLt; exact Nat.lt_of_lt_of_le (by omega) bound)
    | (intro i j; have hi:=i.isLt; have hj:=j.isLt; exact Nat.lt_of_lt_of_le (by omega) bound)

theorem row_result (M : Algebra Ext) (s : State Ext) (token : Nat)
    (delta : Values Ext .bf16 [1,2048]) (column : Fin 2048) :
    (stored M s token delta).mem "out" (token*2048+column.val)=
      Cell.mk .bf16 (storeValues M s token delta (0,column,PUnit.unit)) :=
  State.scatter_readback "out" (expertOffset token) (fun i=>Cell.mk .bf16 (storeValues M s token delta i))
    (registersForStore s token (storeValues M s token delta)) (0,column,PUnit.unit) (expert_offset_injective token)

theorem row_frame (M : Algebra Ext) (s : State Ext) (token : Nat)
    (delta : Values Ext .bf16 [1,2048]) (r : RegionName) (i : Nat)
    (outside : r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) :
    (stored M s token delta).mem r i=s.mem r i := by
  unfold stored writeRow
  apply State.scatter_frame
  exact outside.imp_right fun h j _=>h j.2.1

theorem row_regs (M : Algebra Ext) (s : State Ext) (token : Nat)
    (delta : Values Ext .bf16 [1,2048]) (ready : Axes s) :
    Axes (stored M s token delta) := by
  constructor <;> simp [stored,writeRow,registersForStore,State.scatter_regs,State.setReg,
    ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

