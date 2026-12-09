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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (xWord singleWord read_word)
noncomputable section
set_option linter.unusedVariables false

structure SampleMemory (mem : RegionName → Nat → Cell Ext) : Prop where
  token : ∀ i, mem "x" i = Cell.mk .bf16 (value16 (xWord i))
  router : ∀ i, mem "router" i = Cell.mk .bf16 (value16 zero16)
  gate : ∀ i, mem "gate" i = Cell.mk .bf16 (value16 (singleWord tiny16 i))
  up : ∀ i, mem "up" i = Cell.mk .bf16 (value16 (singleWord big16 i))
  down : ∀ i, mem "down" i = Cell.mk .bf16 (value16 (singleWord downWord i))
  sharedGate : ∀ i, mem "shared_gate" i = Cell.mk .bf16 (value16 zero16)
  sharedUp : ∀ i, mem "shared_up" i = Cell.mk .bf16 (value16 zero16)
  sharedDown : ∀ i, mem "shared_down" i = Cell.mk .bf16 (value16 zero16)

def inputRegions : List RegionName :=
  ["x","router","gate","up","down","shared_gate","shared_up","shared_down"]

theorem preserve_inputs (old new : RegionName → Nat → Cell Ext) (sample : SampleMemory old)
    (frame : ∀ r i, r∈inputRegions → new r i=old r i) : SampleMemory new := by
  constructor <;> intro i
  · rw [frame "x" i (by decide), sample.token]
  · rw [frame "router" i (by decide), sample.router]
  · rw [frame "gate" i (by decide), sample.gate]
  · rw [frame "up" i (by decide), sample.up]
  · rw [frame "down" i (by decide), sample.down]
  · rw [frame "shared_gate" i (by decide), sample.sharedGate]
  · rw [frame "shared_up" i (by decide), sample.sharedUp]
  · rw [frame "shared_down" i (by decide), sample.sharedDown]

structure Axes (tokens : Nat) (s : State Ext) : Prop where
  tokensAxis : s.regs .nat [tokens] "t" = some (fun i=>i.1.val)
  hidden : s.regs .nat [2048] "h" = some (fun i=>i.1.val)
  experts : s.regs .nat [128] "e" = some (fun i=>i.1.val)
  slots : s.regs .nat [6] "j" = some (fun i=>i.1.val)
  intermediate : s.regs .nat [640] "k" = some (fun i=>i.1.val)

def xValues (tokens : Nat) (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [tokens,2048] :=
  fun i=>(mem "x" (i.1.val*2048+i.2.1.val)).read .bf16

def routerValues (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [2048,128] :=
  fun i=>(mem "router" (i.2.1.val*2048+i.1.val)).read .bf16

theorem x_lane {tokens : Nat} (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (r : Fin tokens) (lane : Fin 2048) :
    xValues tokens mem (r,lane,PUnit.unit)=value16 (singleWord one16 lane.val) := by
  have k : (r.val*2048+lane.val)%2048=lane.val := by omega
  simp only [xValues,sample.token,read_word,xWord,singleWord,k]

theorem router_lane (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (i : TileIndex [2048,128]) : routerValues mem i=value16 zero16 := by
  simp only [routerValues,sample.router,read_word]

#axiomsClean x_lane
#axiomsClean router_lane
end
end VeriTile.Triton.FP.MoEPacked.OnN

