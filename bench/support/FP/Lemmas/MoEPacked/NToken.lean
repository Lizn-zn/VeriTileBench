import bench.support.FP.Lemmas.StableTopK.Trace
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
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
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
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 21000
set_option maxHeartbeats 7800000

def packAmount (expert accumulated : Nat) :=
  if expert<6 then accumulated else 0

structure RouteCells (tokens : Nat) (word : Ext) (mem : RegionName→Nat→Cell Ext) : Prop where
  index : ∀ token<tokens, ∀ slot<6, mem "route_index" (token*6+slot)=Cell.mk .nat slot
  weight : ∀ token<tokens, ∀ slot<6, mem "route_prob" (token*6+slot)=Cell.mk .real word

structure PackedCells (size : Nat) (word : Ext) (mem : RegionName→Nat→Cell Ext) : Prop where
  index : ∀ i<size, mem "packed_token" i=Cell.mk .nat i
  weight : ∀ i<size, mem "packed_weight" i=Cell.mk .real word

theorem packed_empty (word : Ext) (mem : RegionName→Nat→Cell Ext) : PackedCells 0 word mem := by
  constructor <;> intro i impossible <;> omega

theorem append_slots (s : State Ext) (expert token : Nat)
    (zero word : Ext) (M : Algebra Ext)
    (old : PackedCells (packAmount expert token) (M.fp32Load word) s.mem) :
    PackedCells (packAmount expert (token+1)) (M.fp32Load word)
      (appendPacked s (packAmount expert token) token (decide (expert<6))
        (weightThrough M zero word expert 6)).mem := by
  by_cases active : expert<6
  · simp only [packAmount,if_pos active,decide_true,appendPacked,if_true,weightThrough,State.setReg_mem,State.write]
    constructor
    · intro i within
      by_cases last : i=token
      · subst i
        simp [active]
      · simp [active,last,Ne.symm last]
        exact old.index i (by unfold packAmount; simp [active]; omega)
    · intro i within
      by_cases last : i=token
      · subst i
        simp [active]
      · simp [active,last,Ne.symm last]
        exact old.weight i (by unfold packAmount; simp [active]; omega)
  · simpa [packAmount,active,appendPacked] using old

theorem append_count (s : State Ext) (expert token : Nat) (weight : Ext)
    (holds : s.regs .nat [] "count"=some (fun _=>packAmount expert token)) :
    (appendPacked s (packAmount expert token) token (decide (expert<6)) weight).regs .nat [] "count" =
      some (fun _=>packAmount expert (token+1)) := by
  by_cases active : expert<6
  · simp [appendPacked,packAmount,active]
  · simpa [appendPacked,packAmount,active] using holds

theorem token_run (M : Algebra Ext) (tokens expert token : Nat) (b : RegionName→Nat)
    (tokenFits : token<tokens) (hi : tokens*6≤b "route_index") (hp : tokens*6≤b "route_prob")
    (ht : tokens≤b "packed_token") (hw : tokens≤b "packed_weight") (s : State Ext)
    (current : s.regs .nat [] "expert"=some (fun _=>expert))
    (count : s.regs .nat [] "count"=some (fun _=>packAmount expert token)) (word : Ext)
    (source : RouteCells tokens word s.mem) (packed : PackedCells (packAmount expert token) (M.fp32Load word) s.mem) :
    ∃ t, Trace M b (tokenCode tokens) (s.setReg "token" .nat [] (fun _=>token)) t ∧
      t.regs .nat [] "count"=some (fun _=>packAmount expert (token+1)) ∧
      PackedCells (packAmount expert (token+1)) (M.fp32Load word) t.mem ∧
      (∀ (r : RegionName) i, r≠"packed_token" → r≠"packed_weight" → t.mem r i=s.mem r i) ∧
      (∀ d shape n, n≠"token" → n≠"count" → n∉slotRegisters → t.regs d shape n=s.regs d shape n) := by
  let fed := s.setReg "token" .nat [] (fun _=>token)
  let init := resetSelect M fed
  have first : Trace M b (tokenInit tokens) fed init := ⟨initial_select M tokens fed,select_safe M tokens b fed⟩
  have ready : SelectRegisters token expert (decide (expert<0)) (weightThrough M (emptyWeight M) word expert 0) init := by
    constructor <;> simp [init,fed,resetSelect,weightThrough,State.setReg,current]
  obtain ⟨middle,ran,safe,selected,mem,frame⟩ := scan_slots M tokens token expert 0 (emptyWeight M) word init
    (by decide) ready (fun j inside=>source.index token tokenFits j inside) (fun j inside=>source.weight token tokenFits j inside)
    b tokenFits hi hp
  have countMiddle : middle.regs .nat [] "count"=some (fun _=>packAmount expert token) := by
    rw [frame .nat [] "count" (by decide)]
    simpa [init,fed,resetSelect,State.setReg] using count
  let result := appendPacked middle (packAmount expert token) token (decide (expert<6))
    (weightThrough M (emptyWeight M) word expert 6)
  have safeCount (n : Nat) (bound : tokens≤n) (on : decide (expert<6)=Bool.true) :
      packAmount expert token<n := by
    have active : expert<6 := of_decide_eq_true on
    simp only [packAmount,if_pos active]
    omega
  have store : Trace M b (packWrite tokens) middle result :=
    ⟨run_append_packed M tokens token expert _ _ _ middle selected countMiddle,
      append_packed_safe M tokens token expert _ _ _ middle selected countMiddle b
        (safeCount _ ht) (safeCount _ hw)⟩
  have previous : PackedCells (packAmount expert token) (M.fp32Load word) middle.mem := by
    rw [mem]
    exact packed
  refine ⟨result,?_,append_count middle expert token _ countMiddle,append_slots middle expert token _ word M previous,?_,?_⟩
  · rw [token_parts]
    exact first.concat ((Trace.rangeStmt ran safe).concat store)
  · intro r i awayT awayW
    have unchanged : result.mem r i=middle.mem r i := by
      by_cases active : expert<6 <;> simp [result,appendPacked,active,State.write,awayT,awayW]
    exact unchanged.trans (congrFun (congrFun mem r) i)
  · intro d shape n notToken notCount notSlot
    have unrelated (name : RegName) (present : name∈slotRegisters) : n≠name := by
      intro eq
      exact notSlot (eq.symm ▸ present)
    have middleFrame : middle.regs d shape n=s.regs d shape n := by
      rw [frame d shape n notSlot]
      simp [init,fed,resetSelect,State.setReg,notToken,unrelated "active" (by decide),unrelated "weight" (by decide)]
    by_cases active : expert<6 <;> simpa [result,appendPacked,active,State.setReg,State.write,notCount] using middleFrame

#axiomsClean token_run
end
end VeriTile.Triton.FP.MoEPacked.OnN

