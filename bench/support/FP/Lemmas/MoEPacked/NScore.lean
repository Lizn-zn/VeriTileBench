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
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile p32 half32 singleWord dot16_available sigmoid_zero)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (dot16)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 25000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

def setupStage (M : Algebra Ext) (tokens : Nat) (s : State Ext) :
    {t : State Ext // run M (setupCode tokens) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupCode,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_axes (M : Algebra Ext) (tokens : Nat) (s : State Ext) :
    Axes tokens (setupStage M tokens s).val := by
  constructor <;> simp [setupStage,State.setReg]

theorem setup_memory (M : Algebra Ext) (tokens : Nat) (s : State Ext) :
    (setupStage M tokens s).val.mem=s.mem := rfl

theorem setup_safe (M : Algebra Ext) (tokens : Nat) (bounds : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M bounds (setupCode tokens) s := by
  simp [setupCode,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

def scores (rest : Algebra Ext) (tokens : Nat) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [tokens,128] :=
  let M := profile rest
  let product := dot16 rest (fun i=>M.cast p32 .bf16 .bf16 (xValues tokens mem i))
    (fun i=>M.cast p32 .bf16 .bf16 (routerValues mem i))
  fun i=>M.unary p32 .sigmoid (M.cast p32 .bf16 .real (M.cast none .fp32 .bf16 (product i)))

structure RoutingRegisters (tokens : Nat) (s : State Ext)
    (remaining : Values Ext .real [tokens,128]) : Prop where
  axes : Axes tokens s
  x : s.regs .bf16 [tokens,2048] "x"=some (xValues tokens s.mem)
  lanes : s.regs .real [tokens,128] "remaining"=some remaining

def scoreStage (rest : Algebra Ext) (tokens : Nat) (s : State Ext) (ready : Axes tokens s) :
    {t : State Ext // run (profile rest) (scoreCode tokens) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [scoreCode,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.tokensAxis,ready.hidden,ready.experts,dot16_available]
  rfl

theorem score_memory (rest : Algebra Ext) (tokens : Nat) (s : State Ext) (ready : Axes tokens s) :
    (scoreStage rest tokens s ready).val.mem=s.mem := rfl

theorem score_registers (rest : Algebra Ext) (tokens : Nat) (s : State Ext) (ready : Axes tokens s) :
    RoutingRegisters tokens (scoreStage rest tokens s ready).val (scores rest tokens s.mem) := by
  constructor
  · constructor <;> simp only [scoreStage,String.reduceEq,if_true,if_false,ready.tokensAxis,
      ready.hidden,ready.experts,ready.slots,ready.intermediate]
  · simp only [scoreStage,String.reduceEq,if_true,if_false,dif_pos rfl,dif_pos trivial,
      xValues,Broadcast.leftIndex,Broadcast.rightIndex]
    all_goals rfl
  · simp only [scoreStage,String.reduceEq,if_true,if_false,dif_pos rfl,dif_pos trivial,scores,xValues,routerValues,
      Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,Function.comp_def,p32,id_eq]
    all_goals rfl

theorem score_safe (rest : Algebra Ext) (tokens : Nat) (bounds : RegionName → Nat)
    (hx : tokens*2048≤bounds "x") (hr : 262144≤bounds "router") (s : State Ext) (ready : Axes tokens s) :
    Safety.traceSafeList (profile rest) bounds (scoreCode tokens) s := by
  simp [scoreCode,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokensAxis,ready.hidden,ready.experts,dot16_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hr)

#axiomsClean score_memory
#axiomsClean score_registers
#axiomsClean score_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

