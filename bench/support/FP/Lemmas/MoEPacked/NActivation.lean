import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.MoEPacked.Source
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NLayout
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProjectionInput
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertAlgebra
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityWords
import bench.support.FP.Lemmas.MoERouterBF16.NRouteLoop
import bench.support.FP.Lemmas.MoERouterBF16.NRouteMemory
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (p32 siluWith activationWith)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 25000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

def activationCode (packed : Bool) (tokens : Nat) :=
  if packed then ((projectionTail Bool.true tokens).drop 8).take 3
  else ((projectionTail Bool.false tokens).drop 4).take 2

def downProjectionCode (packed : Bool) (tokens : Nat) :=
  if packed then ((projectionTail Bool.true tokens).drop 11).take 2
  else ((projectionTail Bool.false tokens).drop 6).take 3

def storeCode (packed : Bool) (tokens : Nat) :=
  if packed then (projectionTail Bool.true tokens).drop 13
  else (projectionTail Bool.false tokens).drop 9

def scaledLane (M : Algebra Ext) (narrow word : Ext) : Ext :=
  M.cast none .real .bf16 (M.binary p32 .real .mul (M.cast p32 .bf16 .real narrow) word)

def activeTile (M : Algebra Ext) (tokens : Nat)
    (g u : Values Ext .bf16 [tokens,640]) : Values Ext .bf16 [tokens,640] :=
  fun i=>activationWith M (g i) (u i)

def weightedTile (M : Algebra Ext) {width : Nat} (tokens : Nat)
    (a : Values Ext .bf16 [tokens,width]) (w : Values Ext .real [tokens,1]) :
    Values Ext .bf16 [tokens,width] :=
  fun i=>scaledLane M (a i) (w (i.1,0,PUnit.unit))

def activationState (M : Algebra Ext) (packed : Bool) (tokens : Nat)
    (g u : Values Ext .bf16 [tokens,640]) (w : Values Ext .real [tokens,1])
    (s : State Ext) : State Ext :=
  let first := s.setReg "a" .bf16 [tokens,640] (fun i=>siluWith M (g i))
  let second := first.setReg "act" .bf16 [tokens,640] (activeTile M tokens g u)
  if packed then second.setReg "act" .bf16 [tokens,640] (weightedTile M tokens (activeTile M tokens g u) w)
  else second

theorem activation_trace (M : Algebra Ext) (packed : Bool) (tokens : Nat)
    (g u : Values Ext .bf16 [tokens,640]) (w : Values Ext .real [tokens,1])
    (s : State Ext)
    (rg : s.regs .bf16 [tokens,640] "g"=some g) (ru : s.regs .bf16 [tokens,640] "u"=some u)
    (rwgt : s.regs .real [tokens,1] "weight"=some w) (b : RegionName→Nat) :
    Trace M b (activationCode packed tokens) s (activationState M packed tokens g u w s) := by
  constructor
  · cases packed <;>
      simp [activationCode,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,candidateTemplate,
        ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,
        State.setReg,numeric,bop,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,
        rg,ru,rwgt,activationState,siluWith,activationWith,activeTile,weightedTile,scaledLane,toFloat,ofFloat,
        Function.comp_apply,p32] <;> rfl
  · cases packed <;>
      simp [activationCode,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,candidateTemplate,
        ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
        Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,run,step,evalExpr,evalComputeOp,evalOp_unfold,
        Option.bind,Option.map,State.setReg,rg,ru,rwgt]

#axiomsClean activation_trace
end
end VeriTile.Triton.FP.MoEPacked.OnN

namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (p32 siluWith activationWith)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 25000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

theorem projection_parts_original (tokens : Nat) :
    projectionCode Bool.false tokens tokens = projectionInput tokens ++ gateCodeOriginal tokens ++
      activationCode Bool.false tokens ++ downProjectionCode Bool.false tokens ++ storeCode Bool.false tokens := rfl

theorem projection_parts_packed (tokens : Nat) :
    projectionCode Bool.true tokens tokens = projectionInput tokens ++ packedInputCode tokens ++ gateDotAndSplit tokens ++
      activationCode Bool.true tokens ++ downProjectionCode Bool.true tokens ++ storeCode Bool.true tokens := rfl

#axiomsClean projection_parts_original
#axiomsClean projection_parts_packed
end
end VeriTile.Triton.FP.MoEPacked.OnN

