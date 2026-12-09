import bench.support.FP.KernelReplay
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Score
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 5000000

theorem exact_indexed (rest : Algebra Carrier) (precision : Option ComputeDType)
    (slot : Nat) (inside : slot<6) :
    (profile rest).indexedMax precision .real (shape:=[16,128]) 1 (remainingWords slot)=
      some (fun _=>value32 half32,fun _=>slot) := by
  inline_lets =>
    let best := stableBest (by decide) (routeWord slot)
    have index : best.val=slot := routing_best slot inside
    have selected : routeWord slot best=half32 := by
      unfold routeWord
      rw [index,if_neg (Nat.lt_irrefl _)]
    change some ((fun _ : TileIndex [16]=>value32 (routeWord slot best)),fun _ : TileIndex [16]=>best.val)=_
    rw [index,selected]
    rfl

theorem exact_maximum (rest : Algebra Carrier) (precision : Option ComputeDType) (slot : Nat) (inside : slot<6) :
    (profile rest).reduceMax precision (shape:=[16,128]) 1 Bool.false (remainingWords slot)=
      fun _=>value32 half32 := by
  funext j
  change value32 ((List.finRange 128).foldl
    (fun a i=>FP.MaximumExact.maximumValue a (routeWord slot i)) inf32)=_
  exact congrArg value32 (routing_top slot inside)

theorem remove_selected (slot : Nat) (j : Fin 128) :
    (if j.val=slot then inf32 else routeWord slot j)=routeWord (slot+1) j := by
  by_cases chosen : j.val=slot
  · have masked : j.val<slot+1 := by omega
    simp only [chosen,if_true,routeWord,masked]
    have small : slot<slot+1 := by omega
    simp [small]
  · have same : j.val<slot ↔ j.val<slot+1 := by omega
    simp only [if_neg chosen,routeWord,same]

#axiomsClean exact_indexed
#axiomsClean exact_maximum
#axiomsClean remove_selected
end
end VeriTile.Triton.FP.MoETopKRenorm

