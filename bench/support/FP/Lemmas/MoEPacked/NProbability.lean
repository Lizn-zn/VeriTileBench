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
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (p32 profile matrixScatter matrixScatter_frame matrixScatter_at zero_literal)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 8500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

def topValues (M : Algebra Ext) (tokens : Nat) (mem : RegionName→Nat→Cell Ext) :
    Values Ext .real [tokens,6] :=
  fun i=>M.fp32Load ((mem "route_score" (i.1.val*6+i.2.1.val)).read .real)

def normalizeTop (M : Algebra Ext) (tokens : Nat) (scores : Values Ext .real [tokens,6]) :
    Values Ext .real [tokens,6] :=
  let sums := M.reduceSum p32 (shape:=[tokens,6]) 1 Bool.true scores
  fun i=>M.binary p32 .real .div (scores i) (M.binary p32 .real .add
    (sums (i.1,0,PUnit.unit)) (M.literal p32 .real 0.00000000000000000001))

def scaledWeight (M : Algebra Ext) (tokens : Nat) (scores : Values Ext .real [tokens,6]) :
    Values Ext .real [tokens,6] :=
  fun i=>M.binary p32 .real .mul (scores i) (M.literal p32 .real 2.826)

def allWeights (M : Algebra Ext) (tokens : Nat) (mem : RegionName→Nat→Cell Ext) :
    Values Ext .real [tokens,6] :=
  scaledWeight M tokens (normalizeTop M tokens (topValues M tokens mem))

def zeroTile (M : Algebra Ext) (tokens : Nat) : Values Ext .bf16 [tokens,2048] :=
  fun _=>M.cast none .real .bf16 (M.literal none .real 0)

def weightRegs (M : Algebra Ext) (tokens : Nat) (s : State Ext) : State Ext :=
  let scores := topValues M tokens s.mem
  let loaded := s.setReg "top" .real [tokens,6] scores
  let normalized := normalizeTop M tokens scores
  let updated := loaded.setReg "top" .real [tokens,6] normalized
  updated.setReg "prob" .real [tokens,6] (scaledWeight M tokens normalized)

def probabilityState (M : Algebra Ext) (tokens : Nat) (s : State Ext) : State Ext :=
  matrixScatter "out" (fun i=>Cell.mk .bf16 (zeroTile M tokens i))
    (matrixScatter "route_prob" (fun i=>Cell.mk .real (allWeights M tokens s.mem i))
      (weightRegs M tokens s))

end
end VeriTile.Triton.FP.MoEPacked.OnN

namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (p32 profile matrixScatter matrixScatter_frame matrixScatter_at zero_literal)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 8500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

theorem probability_run (M : Algebra Ext) (tokens : Nat) (s : State Ext) (ready : Axes tokens s) :
    run M (probabilityCode tokens) s=some (probabilityState M tokens s) := by
  simp [probabilityCode,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,
    Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    State.scatter_regs,store,ready.tokensAxis,ready.hidden,ready.slots,probabilityState,weightRegs,matrixScatter,
    allWeights,topValues,normalizeTop,scaledWeight,zeroTile,toFloat,ofFloat,Function.comp_apply,TileShape.insertAxisIndex]
  rfl

theorem probability_safe (M : Algebra Ext) (tokens : Nat) (bounds : RegionName→Nat)
    (hs : tokens*6≤bounds "route_score") (hp : tokens*6≤bounds "route_prob") (hy : tokens*2048≤bounds "out")
    (s : State Ext) (ready : Axes tokens s) :
    Safety.traceSafeList M bounds (probabilityCode tokens) s := by
  simp [probabilityCode,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,Safety.traceSafeList,
    Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,
    numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokensAxis,ready.hidden,ready.slots]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hs)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)

theorem probability_memory (M : Algebra Ext) (tokens : Nat) (s : State Ext) :
    (probabilityState M tokens s).mem =
      (matrixScatter "out" (fun i=>Cell.mk .bf16 (zeroTile M tokens i))
        (matrixScatter "route_prob" (fun i=>Cell.mk .real (allWeights M tokens s.mem i)) s)).mem := by
  simp only [probabilityState,matrixScatter,FP.SiluExpansion.scatter_memory,weightRegs,State.setReg_mem]

theorem probability_frame (M : Algebra Ext) (tokens : Nat) (s : State Ext)
    (r : RegionName) (i : Nat) (outsideOut : r≠"out") (outsideProb : r≠"route_prob") :
    (probabilityState M tokens s).mem r i=s.mem r i := by
  rw [probability_memory,matrixScatter_frame _ _ i outsideOut,matrixScatter_frame _ _ i outsideProb]

theorem probability_axes (M : Algebra Ext) (tokens : Nat) (s : State Ext) (ready : Axes tokens s) :
    Axes tokens (probabilityState M tokens s) := by
  constructor <;> simp [probabilityState,weightRegs,matrixScatter,State.scatter_regs,State.setReg,
    ready.tokensAxis,ready.hidden,ready.experts,ready.slots,ready.intermediate]

#axiomsClean probability_run
#axiomsClean probability_safe
#axiomsClean probability_memory
end
end VeriTile.Triton.FP.MoEPacked.OnN

