import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import VeriTile.Triton.Float.StructuralSafety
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
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 5000000
set_option linter.unusedVariables false


def xWord (off : Nat) := if off%2048=0 then one16 else zero16
def singleWord (word : Ext) (off : Nat) := if off=0 then word else zero16

structure SampleMemory (mem : RegionName → Nat → Cell Ext) : Prop where
  token : ∀ i, mem "x" i=Cell.mk .bf16 (value16 (xWord i))
  router : ∀ i, mem "router" i=Cell.mk .real (value32 zero32)
  gate : ∀ i, mem "gate" i=Cell.mk .bf16 (value16 (singleWord one16 i))
  up : ∀ i, mem "up" i=Cell.mk .bf16 (value16 (singleWord one16 i))
  down : ∀ i, mem "down" i=Cell.mk .bf16 (value16 (singleWord one16 i))
  sharedGate : ∀ i, mem "shared_gate" i=Cell.mk .bf16 (value16 zero16)
  sharedUp : ∀ i, mem "shared_up" i=Cell.mk .bf16 (value16 zero16)
  sharedDown : ∀ i, mem "shared_down" i=Cell.mk .bf16 (value16 zero16)

theorem preserve_sample (a b : RegionName → Nat → Cell Ext) (sample : SampleMemory a)
    (frame : ∀ (r : RegionName) i, r≠"out" → r≠"route_index" → r≠"route_score" → r≠"route_prob" → b r i=a r i) :
    SampleMemory b := by
  constructor
  · intro i; rw [frame "x" i (by decide) (by decide) (by decide) (by decide)]; exact sample.token i
  · intro i; rw [frame "router" i (by decide) (by decide) (by decide) (by decide)]; exact sample.router i
  · intro i; rw [frame "gate" i (by decide) (by decide) (by decide) (by decide)]; exact sample.gate i
  · intro i; rw [frame "up" i (by decide) (by decide) (by decide) (by decide)]; exact sample.up i
  · intro i; rw [frame "down" i (by decide) (by decide) (by decide) (by decide)]; exact sample.down i
  · intro i; rw [frame "shared_gate" i (by decide) (by decide) (by decide) (by decide)]; exact sample.sharedGate i
  · intro i; rw [frame "shared_up" i (by decide) (by decide) (by decide) (by decide)]; exact sample.sharedUp i
  · intro i; rw [frame "shared_down" i (by decide) (by decide) (by decide) (by decide)]; exact sample.sharedDown i

structure Axes (s : State Ext) : Prop where
  tokens : s.regs .nat [16] "t"=some (fun i=>i.1.val)
  hidden : s.regs .nat [2048] "h"=some (fun i=>i.1.val)
  experts : s.regs .nat [128] "e"=some (fun i=>i.1.val)
  slots : s.regs .nat [6] "j"=some (fun i=>i.1.val)
  intermediate : s.regs .nat [640] "k"=some (fun i=>i.1.val)

def xValues (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,2048] :=
  fun i=>(mem "x" (i.1.val*2048+i.2.1.val)).read .bf16

def routerValues (M : Algebra Ext) (mem : RegionName → Nat → Cell Ext) : Values Ext .real [2048,128] :=
  fun i=>M.fp32Load ((mem "router" (i.2.1.val*2048+i.1.val)).read .real)

def widenX (M : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,2048] :=
  fun i=>M.cast p32 .bf16 .real (xValues mem i)

theorem read_word {α : Type} [Inhabited α] {d : TileDType} (a : FP.Structural.Value α d) :
    (Cell.mk d a).read d=a := by simp [Cell.read]

theorem x_lane (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (row : Fin 16) (lane : Fin 2048) :
    xValues mem (row,lane,PUnit.unit)=value16 (if lane.val=0 then one16 else zero16) := by
  have key : (row.val*2048+lane.val)%2048=lane.val := by omega
  simp only [xValues,sample.token,read_word,xWord,key]

theorem router_lane (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (i : TileIndex [2048,128]) :
    routerValues (profile rest) mem i=value32 zero32 := by
  simp only [routerValues,sample.router,read_word]
  exact (VeriTile.Bench.RoundedExt.Single.back_load 0).trans (VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

