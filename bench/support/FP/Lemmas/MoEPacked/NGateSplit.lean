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
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt (DotOracle DotSupport)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 25000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.reshapeIndex

theorem packed_sizes (tokens : Nat) :
    TileShape.product [tokens,1280]=TileShape.product [tokens,2,640] := rfl

def transposedProjection (tokens : Nat) (raw : Values Ext .bf16 [tokens,1280]) :
    Values Ext .bf16 [tokens,640,2] :=
  transposeValues [tokens] (fun i=>raw (TileShape.reshapeIndex (packed_sizes tokens) i))

def choosePart (tokens : Nat) (p : Fin 2) (raw : Values Ext .bf16 [tokens,1280]) :
    Values Ext .bf16 [tokens,640] :=
  fun i => (transposedProjection tokens raw) (TileShape.appendAxisIndex [tokens,640] i p)

def splitGates (M : Algebra Ext) (dot : DotOracle) (tokens : Nat)
    (x : Values Ext .bf16 [tokens,2048]) (weights : Values Ext .bf16 [2048,1280])
    (s : State Ext) : State Ext :=
  let words := castDot M dot x weights
  let first := s.setReg "gu" .bf16 [tokens,1280] words
  let second := first.setReg "gu" .bf16 [tokens,640,2] (transposedProjection tokens words)
  let withG := second.setReg "g" .bf16 [tokens,640] (choosePart tokens 0 words)
  withG.setReg "u" .bf16 [tokens,640] (choosePart tokens 1 words)

theorem split_gate_run (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (x : Values Ext .bf16 [tokens,2048]) (weights : Values Ext .bf16 [2048,1280])
    (s : State Ext) (xReg : s.regs .bf16 [tokens,2048] "xin"=some x)
    (wReg : s.regs .bf16 [2048,1280] "wp"=some weights) :
    run M (gateDotAndSplit tokens) s=some (splitGates M dot tokens x weights s) := by
  unfold DotSupport at supports
  simp [gateDotAndSplit,projectionTail,projectionCode,branchBody,expertBody,candidateTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,
    ofFloat,toFloat,castDot,splitGates,transposedProjection,choosePart,xReg,wReg,supports,
    if_pos (packed_sizes tokens),Function.comp_apply]
  rfl

theorem split_gate_safe (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (x : Values Ext .bf16 [tokens,2048]) (weights : Values Ext .bf16 [2048,1280])
    (s : State Ext) (xReg : s.regs .bf16 [tokens,2048] "xin"=some x)
    (wReg : s.regs .bf16 [2048,1280] "wp"=some weights) (b : RegionName→Nat) :
    Safety.traceSafeList M b (gateDotAndSplit tokens) s := by
  unfold DotSupport at supports
  simp [gateDotAndSplit,projectionTail,projectionCode,branchBody,expertBody,candidateTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,
    ofFloat,toFloat,xReg,wReg,supports,if_pos (packed_sizes tokens),Function.comp_apply]

theorem selected_gate_word (tokens : Nat) (part : Fin 2)
    (raw : Values Ext .bf16 [tokens,1280]) (row : Fin tokens) (col : Fin 640) :
    choosePart tokens part raw (row,col,PUnit.unit) = raw (row,packedColumn part col,PUnit.unit) :=
  split_after_transpose tokens (packed_sizes tokens) raw row col part

#axiomsClean split_gate_run
#axiomsClean split_gate_safe
#axiomsClean selected_gate_word
end
end VeriTile.Triton.FP.MoEPacked.OnN

