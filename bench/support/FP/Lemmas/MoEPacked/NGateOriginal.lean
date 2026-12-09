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
import bench.support.FP.Lemmas.MoEPacked.NInputs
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
set_option maxRecDepth 24000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false

def gateMatrix (mem : RegionName→Nat→Cell Ext) (region : RegionName) (expert : Nat) :
    Values Ext .bf16 [2048,640] :=
  fun j=>(mem region (expert*1310720+j.2.1.val*2048+j.1.val)).read .bf16

def castDot (M : Algebra Ext) (dot : DotOracle) {m k n : Nat}
    (x : Values Ext .bf16 [m,k]) (w : Values Ext .bf16 [k,n]) : Values Ext .bf16 [m,n] :=
  fun i=>M.cast none .fp32 .bf16 (dot x w i)

structure GateReady (tokens expert : Nat) (s : State Ext) : Prop where
  axes : Axes tokens s
  expertReg : s.regs .nat [] "expert"=some (fun _=>expert)
  inputReg : s.regs .bf16 [tokens,2048] "xin"=some (xValues tokens s.mem)

theorem projection_setup_gate (M : Algebra Ext) (tokens expert : Nat) (word : Ext)
    (s : State Ext) (axes : Axes tokens s) (current : s.regs .nat [] "expert"=some (fun _=>expert)) :
    GateReady tokens expert (projectionSetup M tokens word s) := by
  constructor
  · constructor <;> simp [projectionSetup,State.setReg,axes.tokensAxis,axes.hidden,axes.experts,axes.slots,axes.intermediate]
  · simpa [projectionSetup,State.setReg] using current
  · simp [projectionSetup,State.setReg]

def gateCodeOriginal (tokens : Nat) := (projectionTail Bool.false tokens).take 4

def separateGates (M : Algebra Ext) (dot : DotOracle) (tokens expert : Nat) (s : State Ext) : State Ext :=
  let gate := gateMatrix s.mem "gate" expert
  let up := gateMatrix s.mem "up" expert
  let withG := s.setReg "wg" .bf16 [2048,640] gate
  let withU := withG.setReg "wu" .bf16 [2048,640] up
  let narrowG := withU.setReg "g" .bf16 [tokens,640] (castDot M dot (xValues tokens s.mem) gate)
  narrowG.setReg "u" .bf16 [tokens,640] (castDot M dot (xValues tokens s.mem) up)

theorem old_gate_run (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens expert : Nat) (s : State Ext) (ready : GateReady tokens expert s) :
    run M (gateCodeOriginal tokens) s=some (separateGates M dot tokens expert s) := by
  unfold DotSupport at supports
  simp [gateCodeOriginal,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,numeric,bop,Region.cast,
    ComputeDType.eraseDType,State.setReg,Broadcast.leftIndex,Broadcast.rightIndex,ready.axes.hidden,
    ready.axes.intermediate,ready.expertReg,ready.inputReg,supports,separateGates,gateMatrix,castDot,
    ofFloat,toFloat,Function.comp_apply]
  rfl

theorem old_gate_safe (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens expert : Nat) (s : State Ext) (ready : GateReady tokens expert s) (expertFits : expert<128)
    (b : RegionName→Nat) (hg : 167772160≤b "gate") (hu : 167772160≤b "up") :
    Safety.traceSafeList M b (gateCodeOriginal tokens) s := by
  unfold DotSupport at supports
  simp [gateCodeOriginal,projectionTail,projectionCode,branchBody,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,Option.map,numeric,bop,Region.cast,ComputeDType.eraseDType,State.setReg,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.axes.hidden,ready.axes.intermediate,ready.expertReg,
    ready.inputReg,supports]
  refine ⟨?_,?_⟩
  · intro i j
    have boundI := i.isLt
    have boundJ := j.isLt
    exact Nat.lt_of_lt_of_le (by omega) hg
  · intro i j
    have boundI := i.isLt
    have boundJ := j.isLt
    exact Nat.lt_of_lt_of_le (by omega) hu

#axiomsClean old_gate_run
#axiomsClean old_gate_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

