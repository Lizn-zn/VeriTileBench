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
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.PackSource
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
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 12000
set_option maxHeartbeats 5000000

def slotRegisters : List RegName := ["slot","route","prob","selected","active","weight"]

theorem slot_preserves (M : Algebra Ext) (tokens token expert slot : Nat)
    (a : Bool) (w v : Ext) (s : State Ext) (ready : SelectRegisters token expert a w s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat slot)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .real v)
    (d : TileDType) (shape : TileShape) (reg : RegName) (untouched : reg ∉ slotRegisters) :
    (chooseSlot M tokens token expert slot a w v s ready index prob).val.regs d shape reg = s.regs d shape reg := by
  have different (name : RegName) (h : name∈slotRegisters) : reg≠name := by
    intro eq
    exact untouched (eq.symm ▸ h)
  simp only [chooseSlot, if_neg (different "slot" (by decide)),
    if_neg (different "route" (by decide)), if_neg (different "prob" (by decide)),
    if_neg (different "selected" (by decide)), if_neg (different "active" (by decide)),
    if_neg (different "weight" (by decide))]


theorem decide_selected (slot expert : Nat) :
    (decide (expert<slot) || decide (slot=expert)) = decide (expert<slot+1) := by
  by_cases equal : slot=expert
  · subst slot
    simp
  · have same : expert<slot ↔ expert<slot+1 := by omega
    simp [equal,same]

def weightThrough (M : Algebra Ext) (initial value : Ext) (expert slot : Nat) :=
  if expert<slot then M.fp32Load value else initial

theorem next_weight (M : Algebra Ext) (initial value : Ext) (expert slot : Nat) :
    (if slot=expert then M.fp32Load value else weightThrough M initial value expert slot) =
      weightThrough M initial value expert (slot+1) := by
  unfold weightThrough
  by_cases same : slot=expert
  · subst slot
    simp
  · have earlier : expert<slot ↔ expert<slot+1 := by omega
    simp [same,earlier]

theorem scan_slots (M : Algebra Ext) (tokens token expert slot : Nat) (start limit : Ext)
    (s : State Ext) (base : slot≤6)
    (ready : SelectRegisters token expert (decide (expert<slot)) (weightThrough M start limit expert slot) s)
    (indices : ∀ j, j<6 → s.mem "route_index" (token*6+j)=Cell.mk .nat j)
    (weights : ∀ j, j<6 → s.mem "route_prob" (token*6+j)=Cell.mk .real limit)
    (b : RegionName→Nat) (tokenFits : token<tokens)
    (hi : tokens*6≤b "route_index") (hp : tokens*6≤b "route_prob") :
    ∃ t, range M "slot" slot 6 1 (packingSlot tokens) s=some t ∧
      Safety.rangeSafe M b "slot" slot 6 1 (packingSlot tokens) s ∧
      SelectRegisters token expert (decide (expert<6)) (weightThrough M start limit expert 6) t ∧
      t.mem=s.mem ∧ ∀ d shape reg, reg∉slotRegisters → t.regs d shape reg=s.regs d shape reg := by
  by_cases inside : slot<6
  · let picked := chooseSlot M tokens token expert slot _ _ limit s ready (indices slot inside) (weights slot inside)
    have regs := slot_registers M tokens token expert slot _ _ limit s ready (indices slot inside) (weights slot inside)
    rw [decide_selected,next_weight] at regs
    have mem : picked.val.mem=s.mem :=
      slot_memory M tokens token expert slot _ _ limit s ready (indices slot inside) (weights slot inside)
    obtain ⟨t,ran,safe,regsT,memT,frameT⟩ := scan_slots M tokens token expert (slot+1) start limit picked.val
      (by omega) regs (fun j fit=>by rw [mem]; exact indices j fit) (fun j fit=>by rw [mem]; exact weights j fit)
      b tokenFits hi hp
    refine ⟨t,?_,?_,regsT,memT.trans mem,?_⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,picked.property,bind,Option.bind,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,picked.property]
      exact ⟨slot_safe M tokens token expert slot _ _ limit s ready (indices slot inside) (weights slot inside)
        tokenFits inside b hi hp,safe⟩
    · intro d shape reg unused
      exact (frameT d shape reg unused).trans
        (slot_preserves M tokens token expert slot _ _ limit s ready (indices slot inside) (weights slot inside)
          d shape reg unused)
  · have finish : slot=6 := by omega
    subst slot
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,ready,rfl,fun _ _ _ _=>rfl⟩
termination_by 6-slot
decreasing_by omega

#axiomsClean scan_slots
end
end VeriTile.Triton.FP.MoEPacked.OnN

