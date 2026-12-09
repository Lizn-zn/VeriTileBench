import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteExecution
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def stripeOffset (slot : Nat) (i : TileIndex [16]) : Nat := i.1.val*6+slot

def routeScatter (s : State Ext) (slot : Nat) (region : RegionName) (v : Cell Ext) : State Ext :=
  (TileShape.allIndices [16]).foldl (fun t j=>t.write region (stripeOffset slot j) v) s

theorem stripe_injective (slot : Nat) : Function.Injective (stripeOffset slot) := by
  intro a b h
  have eq : a.1.val=b.1.val := by unfold stripeOffset at h; omega
  exact Prod.ext (Fin.ext eq) (Subsingleton.elim _ _)

theorem stripe_write (s : State Ext) (slot : Nat) (r : RegionName) (value : Cell Ext) (row : Fin 16) :
    (routeScatter s slot r value).mem r (row.val*6+slot)=value :=
  State.scatter_readback r (stripeOffset slot) (fun _=>value) s (row,PUnit.unit) (stripe_injective slot)

theorem stripe_frame (s : State Ext) (slot : Nat) (region : RegionName) (value : Cell Ext)
    (r : RegionName) (index : Nat)
    (outside : r≠region ∨ ∀ i : TileIndex [16], index≠stripeOffset slot i) :
    (routeScatter s slot region value).mem r index=s.mem r index :=
  State.scatter_frame region (stripeOffset slot) (fun _=>value) _ r index
    (outside.imp_right fun h j _=>h j) s

structure Routed (mem : RegionName → Nat → Cell Ext) (slots : Nat) : Prop where
  index : ∀ (i : Fin 16) j, j<slots → mem "route_index" (i.val*6+j)=Cell.mk .nat j
  score : ∀ (i : Fin 16) j, j<slots → mem "route_score" (i.val*6+j)=Cell.mk .real (value32 half32)

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem route_writes (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) :
    (routeStep rest slot inside s ready).val.mem=
      (routeScatter (routeScatter s slot "route_index" (Cell.mk .nat slot)) slot "route_score"
        (Cell.mk .real (value32 half32))).mem := by
  simp only [routeStep,routeScatter,stripeOffset,FP.SiluExpansion.scatter_memory,State.setReg,State.scatter_regs,
    bop,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,id_eq]

theorem route_index_written (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) (row : Fin 16) :
    (routeStep rest slot inside s ready).val.mem "route_index" (row.val*6+slot)=Cell.mk .nat slot := by
  rw [route_writes,stripe_frame _ _ "route_score" _ _ _ (Or.inl (by decide))]
  exact stripe_write s slot "route_index" _ row

theorem route_score_written (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) (row : Fin 16) :
    (routeStep rest slot inside s ready).val.mem "route_score" (row.val*6+slot)=Cell.mk .real (value32 half32) := by
  rw [route_writes]
  exact stripe_write _ slot "route_score" _ row

theorem route_frame (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) (r : RegionName) (i : Nat)
    (unchanged : (r≠"route_index" ∧ r≠"route_score") ∨ ∀ j : TileIndex [16], i≠stripeOffset slot j) :
    (routeStep rest slot inside s ready).val.mem r i=s.mem r i := by
  rw [route_writes]
  rcases unchanged with ⟨hi,hs⟩|offset
  · rw [stripe_frame _ _ _ _ _ _ (Or.inl hs),stripe_frame _ _ _ _ _ _ (Or.inl hi)]
  · rw [stripe_frame _ _ _ _ _ _ (Or.inr offset),stripe_frame _ _ _ _ _ _ (Or.inr offset)]

theorem route_registers (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) :
    RoutingRegisters (routeStep rest slot inside s ready).val (remainingWords (slot+1)) := by
  constructor
  · constructor <;> simp [routeStep,State.setReg,State.scatter_regs,
      ready.axes.tokens,ready.axes.hidden,ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
  · have same : xValues (routeStep rest slot inside s ready).val.mem=xValues s.mem := by
      funext i
      exact congrArg (Cell.read .bf16) (route_frame rest slot inside s ready "x"
        (i.1.val*2048+i.2.1.val) (Or.inl ⟨by decide,by decide⟩))
    have old : (routeStep rest slot inside s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
      simp [routeStep,State.setReg,State.scatter_regs]
    exact old.trans (ready.x.trans (congrArg some same.symm))
  · simp [routeStep,State.setReg,State.scatter_regs]
    funext i
    rcases i with ⟨row,col,tail⟩
    cases tail
    have minus : (profile rest).negInf=value32 inf32 := rfl
    have equal := congrArg value32 (remove_selected slot col)
    simp only [bop,Broadcast.leftIndex,Broadcast.rightIndex,remainingWords,minus,numericEq]
    by_cases now : col.val=slot <;> simpa only [now,decide_true,decide_false,if_true,if_false] using equal

theorem route_preserved (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) (old : Routed s.mem slot) :
    Routed (routeStep rest slot inside s ready).val.mem (slot+1) := by
  have different (i : Fin 16) (j : Nat) (earlier : j<slot) (p : TileIndex [16]) :
      i.val*6+j≠stripeOffset slot p := by unfold stripeOffset; omega
  constructor
  · intro i j processed
    by_cases now : j=slot
    · subst j
      exact route_index_written rest slot inside s ready i
    · have earlier : j<slot := by omega
      rw [route_frame rest slot inside s ready "route_index" _ (Or.inr (different i j earlier))]
      exact old.index i j earlier
  · intro i j processed
    by_cases now : j=slot
    · subst j
      exact route_score_written rest slot inside s ready i
    · have earlier : j<slot := by omega
      rw [route_frame rest slot inside s ready "route_score" _ (Or.inr (different i j earlier))]
      exact old.score i j earlier


end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

