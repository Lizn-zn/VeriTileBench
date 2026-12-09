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
import bench.support.FP.Lemmas.MoEPacked.NActivation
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
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt (DotOracle DotSupport)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (p32 matrixScatter matrixScatter_frame matrixScatter_at read_word)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 400000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

def downMatrix (mem : RegionName→Nat→Cell Ext) (expert : Nat) :
    Values Ext .bf16 [640,2048] :=
  fun i=>(mem "down" (expert*1310720+i.2.1.val*640+i.1.val)).read .bf16

def downContribution (M : Algebra Ext) (dot : DotOracle) (packed : Bool) (tokens expert : Nat)
    (act : Values Ext .bf16 [tokens,640]) (w : Values Ext .real [tokens,1])
    (s : State Ext) : Values Ext .bf16 [tokens,2048] :=
  let got := castDot M dot act (downMatrix s.mem expert)
  if packed then got else weightedTile M tokens got w

def downState (M : Algebra Ext) (dot : DotOracle) (packed : Bool) (tokens expert : Nat)
    (act : Values Ext .bf16 [tokens,640]) (w : Values Ext .real [tokens,1])
    (s : State Ext) : State Ext :=
  let wd := downMatrix s.mem expert
  let first := s.setReg "wd" .bf16 [640,2048] wd
  let got := castDot M dot act wd
  let second := first.setReg "y" .bf16 [tokens,2048] got
  if packed then second else second.setReg "y" .bf16 [tokens,2048] (weightedTile M tokens got w)

theorem down_trace (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (packed : Bool) (tokens expert : Nat) (s : State Ext) (axes : Axes tokens s)
    (current : s.regs .nat [] "expert"=some (fun _=>expert)) (he : expert<128)
    (act : Values Ext .bf16 [tokens,640]) (weight : Values Ext .real [tokens,1])
    (ha : s.regs .bf16 [tokens,640] "act"=some act) (hw : s.regs .real [tokens,1] "weight"=some weight)
    (b : RegionName→Nat) (hd : 167772160≤b "down") :
    Trace M b (downProjectionCode packed tokens) s (downState M dot packed tokens expert act weight s) := by
  unfold DotSupport at supports
  constructor
  · cases packed <;>
      simp [downProjectionCode,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,candidateTemplate,
        ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,
        State.setReg,numeric,bop,ComputeDType.eraseDType,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
        axes.hidden,axes.intermediate,current,ha,hw,supports,downState,downMatrix,castDot,weightedTile,scaledLane,
        p32,ofFloat,toFloat,Function.comp_apply] <;> rfl
  · cases packed <;>
      simp [downProjectionCode,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,candidateTemplate,
        ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
        Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,
        evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,numeric,bop,ComputeDType.eraseDType,
        Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,axes.hidden,axes.intermediate,current,ha,hw,supports]
    all_goals intro i j
    all_goals
      have ih := i.isLt
      have jh := j.isLt
      exact Nat.lt_of_lt_of_le (by omega) hd

theorem contribution_reg (M : Algebra Ext) (dot : DotOracle) (packed : Bool)
    (tokens expert : Nat) (act : Values Ext .bf16 [tokens,640]) (weight : Values Ext .real [tokens,1])
    (s : State Ext) :
    (downState M dot packed tokens expert act weight s).regs .bf16 [tokens,2048] "y" =
      some (downContribution M dot packed tokens expert act weight s) := by
  cases packed <;> simp [downState,downContribution]

def outputTile (tokens : Nat) (mem : RegionName→Nat→Cell Ext) : Values Ext .bf16 [tokens,2048] :=
  fun i=>(mem "out" (i.1.val*2048+i.2.1.val)).read .bf16

def addOutput (M : Algebra Ext) (acc contribution : Ext) :=
  M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add acc contribution)

def writeOutput (M : Algebra Ext) (tokens : Nat) (y : Values Ext .bf16 [tokens,2048])
    (s : State Ext) : State Ext :=
  let old := outputTile tokens s.mem
  let initialized := s.setReg "out" .bf16 [tokens,2048] old
  matrixScatter "out" (fun i=>Cell.mk .bf16 (addOutput M (old i) (y i))) initialized

theorem output_trace (M : Algebra Ext) (packed : Bool) (tokens : Nat)
    (s : State Ext) (hidden : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (rows : s.regs .nat [tokens] "tokens"=some (fun i=>i.1.val))
    (y : Values Ext .bf16 [tokens,2048]) (current : s.regs .bf16 [tokens,2048] "y"=some y)
    (b : RegionName→Nat) (ho : tokens*2048≤b "out") :
    Trace M b (storeCode packed tokens) s (writeOutput M tokens y s) := by
  constructor
  · cases packed <;>
      simp [storeCode,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,candidateTemplate,
        ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,
        numeric,bop,ComputeDType.eraseDType,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,hidden,rows,current,
        writeOutput,outputTile,addOutput,matrixScatter,store,State.scatter_regs,p32,toFloat,ofFloat,Function.comp_apply] <;> rfl
  · cases packed <;>
      simp [storeCode,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,candidateTemplate,
        ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
        Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,
        evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,numeric,bop,ComputeDType.eraseDType,
        Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,hidden,rows,current]
    all_goals constructor
    all_goals first
      | (intro i j; have ih := i.isLt; have jh := j.isLt; exact Nat.lt_of_lt_of_le (by omega) ho)
      | (split <;> trivial)

theorem output_frame (M : Algebra Ext) (tokens : Nat) (y : Values Ext .bf16 [tokens,2048])
    (s : State Ext) (r : RegionName) (i : Nat) (different : r≠"out") :
    (writeOutput M tokens y s).mem r i=s.mem r i := by
  unfold writeOutput
  rw [matrixScatter_frame _ _ i different]
  rfl

theorem output_readback (M : Algebra Ext) (tokens : Nat) (y : Values Ext .bf16 [tokens,2048])
    (s : State Ext) (row : Fin tokens) (col : Fin 2048) :
    (writeOutput M tokens y s).mem "out" (row.val*2048+col.val) =
      Cell.mk .bf16 (addOutput M (outputTile tokens s.mem (row,col,PUnit.unit)) (y (row,col,PUnit.unit))) := by
  unfold writeOutput
  rw [matrixScatter_at]

#axiomsClean down_trace
#axiomsClean output_trace
#axiomsClean output_readback
end
end VeriTile.Triton.FP.MoEPacked.OnN

