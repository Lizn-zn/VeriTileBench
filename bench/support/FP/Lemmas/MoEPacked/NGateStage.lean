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
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NLayout
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NPrefix
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProbabilityWords
import bench.support.FP.Lemmas.MoEPacked.NProjectionInput
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteLoop
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NScoreWords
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
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 23000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

def gateCode (packed : Bool) (tokens : Nat) :=
  if packed then packedInputCode tokens++gateDotAndSplit tokens else gateCodeOriginal tokens

def takenGate (M : Algebra Ext) (dot : DotOracle) (packed isUp : Bool) (tokens expert : Nat)
    (mem : RegionName→Nat→Cell Ext) : Values Ext .bf16 [tokens,640] :=
  if packed then
    choosePart tokens (if isUp then 1 else 0) (castDot M dot (xValues tokens mem) (packedGateMatrix mem expert))
  else
    castDot M dot (xValues tokens mem) (gateMatrix mem (if isUp then "up" else "gate") expert)

def gateState (M : Algebra Ext) (dot : DotOracle) (packed : Bool)
    (tokens expert : Nat) (s : State Ext) (ready : GateReady tokens expert s) : State Ext :=
  if packed then
    splitGates M dot tokens (xValues tokens s.mem) (packedGateMatrix s.mem expert)
      (packedInputs M tokens expert s ready).val
  else separateGates M dot tokens expert s

theorem gate_stage_trace (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (packed : Bool) (tokens expert : Nat) (s : State Ext) (ready : GateReady tokens expert s)
    (b : RegionName→Nat) (bounds : Fits tokens b) (active : expert<128) :
    Trace M b (gateCode packed tokens) s (gateState M dot packed tokens expert s ready) := by
  cases packed
  · exact ⟨old_gate_run M dot supports tokens expert s ready,
      old_gate_safe M dot supports tokens expert s ready active b bounds.gate bounds.up⟩
  · let mid := packedInputs M tokens expert s ready
    have first : Trace M b (packedInputCode tokens) s mid.val :=
      ⟨mid.property,packed_input_safe M tokens expert s ready active b bounds.gate bounds.up⟩
    have x : mid.val.regs .bf16 [tokens,2048] "xin"=some (xValues tokens s.mem) := by
      simpa [mid,packedInputs,State.setReg] using ready.inputReg
    have w := packed_input_regs M tokens expert s ready
    exact first.concat ⟨split_gate_run M dot supports tokens _ _ mid.val x w,
      split_gate_safe M dot supports tokens _ _ mid.val x w b⟩

theorem gate_state_mem (M : Algebra Ext) (dot : DotOracle) (packed : Bool) (tokens expert : Nat)
    (s : State Ext) (ready : GateReady tokens expert s) :
    (gateState M dot packed tokens expert s ready).mem=s.mem := by
  cases packed <;> rfl

theorem gate_read (M : Algebra Ext) (dot : DotOracle) (packed : Bool) (tokens expert : Nat)
    (s : State Ext) (ready : GateReady tokens expert s) :
    (gateState M dot packed tokens expert s ready).regs .bf16 [tokens,640] "g" =
      some (takenGate M dot packed Bool.false tokens expert s.mem) ∧
    (gateState M dot packed tokens expert s ready).regs .bf16 [tokens,640] "u" =
      some (takenGate M dot packed Bool.true tokens expert s.mem) := by
  cases packed <;> constructor <;> simp [gateState,separateGates,splitGates,takenGate,State.setReg]

def gateRegisters : List RegName := ["pk","wg","wu","wp","g","u","gu"]

theorem gate_register_frame (M : Algebra Ext) (dot : DotOracle) (packed : Bool)
    (tokens expert : Nat) (s : State Ext) (ready : GateReady tokens expert s)
    (d : TileDType) (shape : TileShape) (n : RegName) (away : n∉gateRegisters) :
    (gateState M dot packed tokens expert s ready).regs d shape n=s.regs d shape n := by
  have unused (r : RegName) (h : r∈gateRegisters) : n≠r := by
    intro e
    exact away (e.symm ▸ h)
  cases packed <;>
    simp [gateState,separateGates,splitGates,packedInputs,State.setReg,
      unused "pk" (by decide),unused "wg" (by decide),unused "wu" (by decide),unused "wp" (by decide),
      unused "g" (by decide),unused "u" (by decide),unused "gu" (by decide)]

#axiomsClean gate_stage_trace
#axiomsClean gate_read
#axiomsClean gate_register_frame
end
end VeriTile.Triton.FP.MoEPacked.OnN

