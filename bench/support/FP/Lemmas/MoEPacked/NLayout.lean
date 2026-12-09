import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.Model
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
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
noncomputable section
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

theorem get_uniform_row {α β : Type} (rows : List α) (cells : α→List β) (cols : Nat)
    (uniform : ∀ row∈rows, (cells row).length=cols)
    (row col : Nat) (validRow : row<rows.length) (validCol : col<cols) :
    (rows.flatMap cells)[row*cols+col]?=(cells rows[row])[col]? := by
  induction rows generalizing row with
  | nil => simp at validRow
  | cons first rest ih =>
    have width := uniform first (by simp)
    cases row with
    | zero =>
      simp only [List.flatMap_cons,Nat.zero_mul,Nat.zero_add,List.getElem_cons_zero]
      rw [List.getElem?_append_left (width.symm ▸ validCol)]
    | succ i =>
      have residual : i<rest.length := by simpa using validRow
      have bound : (cells first).length≤(i+1)*cols+col := by
        rw [width,Nat.succ_mul]
        omega
      simp only [List.flatMap_cons,List.getElem_cons_succ]
      rw [List.getElem?_append_right bound,width,Nat.succ_mul]
      have offset : i*cols+cols+col-cols=i*cols+col := by omega
      rw [offset]
      exact ih (fun row hr=>uniform row (by simp [hr])) i residual

theorem enumeration_at (shape : TileShape) (index : TileIndex shape) :
    (TileShape.allIndices shape)[TileShape.linearIndex shape index]?=some index := by
  induction shape with
  | nil =>
    cases index
    rfl
  | cons n rest ih =>
    rcases index with ⟨major,minor⟩
    change ((List.finRange n).flatMap (fun i=>(TileShape.allIndices rest).map fun j=>(i,j)))[major.val*TileShape.product rest+TileShape.linearIndex rest minor]?=some (major,minor)
    have majorIn : major.val<(List.finRange n).length := by simpa using major.isLt
    rw [get_uniform_row _ _ (TileShape.product rest)
      (fun _ _=>by simp) _ _ majorIn (TileShape.linearIndex_lt rest minor)]
    simp only [List.getElem?_map,ih,List.getElem_finRange,Option.map_some]
    rfl

theorem reshape_at {a b : TileShape} (sizes : TileShape.product a=TileShape.product b)
    (inputIndex : TileIndex a) (outputIndex : TileIndex b)
    (same : TileShape.linearIndex a inputIndex=TileShape.linearIndex b outputIndex) :
    TileShape.reshapeIndex sizes outputIndex=inputIndex := by
  unfold TileShape.reshapeIndex
  apply Option.some.inj
  rw [← List.getElem?_eq_getElem,← same,enumeration_at]

def packedColumn (part : Fin 2) (col : Fin 640) : Fin 1280 :=
  ⟨part.val*640+col.val, by have a:=part.isLt; have b:=col.isLt; omega⟩

theorem packed_reshape_index (tokens : Nat) (same : TileShape.product [tokens,1280]=TileShape.product [tokens,2,640])
    (row : Fin tokens) (col : Fin 640) (part : Fin 2) :
    TileShape.reshapeIndex same (row,part,col,PUnit.unit)=(row,packedColumn part col,PUnit.unit) := by
  apply reshape_at
  simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,packedColumn]

theorem split_after_transpose (tokens : Nat) (same : TileShape.product [tokens,1280]=TileShape.product [tokens,2,640])
    (packed : Values Ext .bf16 [tokens,1280]) (row : Fin tokens) (col : Fin 640) (side : Fin 2) :
    transposeValues [tokens] (fun i=>packed (TileShape.reshapeIndex same i))
      (TileShape.appendAxisIndex [tokens,640] (row,col,PUnit.unit) side) =
      packed (row,packedColumn side col,PUnit.unit) := by
  change packed (TileShape.reshapeIndex same (row,side,col,PUnit.unit))=_
  rw [packed_reshape_index]

#axiomsClean packed_reshape_index
#axiomsClean split_after_transpose
end
end VeriTile.Triton.FP.MoEPacked.OnN

