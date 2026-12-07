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
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 4200000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


attribute [local irreducible]  matrixScatter normalizedWeight zerosTile weight16
  List.finRange TileShape.allIndices

theorem weight_readback (s : State Ext) (actual : RegionName → Nat → Cell Ext)
    (weights : TileIndex [16,6] → Cell Ext) (zeros : TileIndex [16,2048] → Cell Ext)
    (writes : actual = (matrixScatter "out" zeros (matrixScatter "route_prob" weights s)).mem)
    (row : Fin 16) (slot : Fin 6) :
    actual "route_prob" (row.val * 6 + slot.val) = weights (row, slot, PUnit.unit) := by
  let offset := row.val * 6 + slot.val
  calc
    _ = (matrixScatter "out" zeros (matrixScatter "route_prob" weights s)).mem "route_prob" offset :=
      congrArg (fun mem => mem "route_prob" offset) writes
    _ = (matrixScatter "route_prob" weights s).mem "route_prob" offset :=
      matrixScatter_frame zeros _ offset (by decide)
    _ = _ := matrixScatter_at "route_prob" weights s row slot

theorem zero_readback (s : State Ext) (actual : RegionName → Nat → Cell Ext)
    (weights : TileIndex [16,6] → Cell Ext) (zeros : TileIndex [16,2048] → Cell Ext)
    (writes : actual = (matrixScatter "out" zeros (matrixScatter "route_prob" weights s)).mem)
    (row : Fin 16) (i : Fin 2048) :
    actual "out" (row.val * 2048 + i.val) = zeros (row, i, PUnit.unit) :=
  (congrArg (fun mem => mem "out" (row.val * 2048 + i.val)) writes).trans
    (matrixScatter_at "out" zeros (matrixScatter "route_prob" weights s) row i)

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 4200000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false


attribute [local irreducible] probStage matrixScatter normalizedWeight zerosTile weight16
  List.finRange TileShape.allIndices

theorem probability_written (rest : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s)
    (routed : Routed s.mem 6) (row : Fin 16) (slot : Fin 6) :
    (probStage (profile rest) candidate s ready).val.mem "route_prob" (row.val * 6 + slot.val) =
      Cell.mk .bf16 (value16 (weight16 candidate)) := by
  let weights : TileIndex [16,6] → Cell Ext :=
    fun i => Cell.mk .bf16 (normalizedWeight rest candidate s.mem i)
  let zeros : TileIndex [16,2048] → Cell Ext := fun i => Cell.mk .bf16 (zerosTile rest i)
  have atWeight := weight_readback s (probStage (profile rest) candidate s ready).val.mem weights zeros
    (probability_memory rest candidate s ready) row slot
  exact atWeight.trans (congrArg (Cell.mk .bf16)
    (probability_word rest candidate s routed (row, slot, PUnit.unit)))

theorem zero_written (rest : Algebra Ext) (candidate : Bool) (s : State Ext) (ready : Axes s)
    (row : Fin 16) (i : Fin 2048) :
    (probStage (profile rest) candidate s ready).val.mem "out" (row.val * 2048 + i.val) =
      Cell.mk .bf16 (value16 zero16) := by
  let weights : TileIndex [16,6] → Cell Ext :=
    fun j => Cell.mk .bf16 (normalizedWeight rest candidate s.mem j)
  let zeros : TileIndex [16,2048] → Cell Ext := fun j => Cell.mk .bf16 (zerosTile rest j)
  have atZero := zero_readback s (probStage (profile rest) candidate s ready).val.mem weights zeros
    (probability_memory rest candidate s ready) row i
  exact atZero.trans (congrArg (Cell.mk .bf16) (zero_tile rest (row, i, PUnit.unit)))


end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

