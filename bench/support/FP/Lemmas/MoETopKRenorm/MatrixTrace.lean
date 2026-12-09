import bench.support.FP.DenseTile
import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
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
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm

open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier)
def matrixScatter {rows cols : Nat} (r : RegionName)
    (values : TileIndex [rows, cols] → Cell Carrier) (s : State Carrier) : State Carrier :=
  (TileShape.allIndices [rows, cols]).foldl
    (fun t i => t.write r (i.1.val * cols + i.2.1.val) (values i)) s

theorem matrixScatter_frame {rows cols : Nat} {r q : RegionName}
    (values : TileIndex [rows, cols] → Cell Carrier) (s : State Carrier)
    (off : Nat) (different : q ≠ r) :
    (matrixScatter r values s).mem q off = s.mem q off :=
  DenseTile.matrix_frame rows cols r values s q off (Or.inl different)

theorem matrixScatter_at {rows cols : Nat} (r : RegionName)
    (values : TileIndex [rows, cols] → Cell Carrier) (s : State Carrier)
    (row : Fin rows) (col : Fin cols) :
    (matrixScatter r values s).mem r (row.val * cols + col.val) =
      values (row, col, PUnit.unit) := by
  simpa only [matrixScatter, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
    DenseTile.read [rows, cols] r values s (row, col, PUnit.unit)

theorem safe_pure_list {α : Type} [Inhabited α] {M : Algebra α}
    {bounds : RegionName → Nat} {code : List ComputeStmt} {s : State α}
    (safe : ∀ stmt ∈ code, ∀ state : State α, Safety.stepSafe M bounds stmt state) :
    Safety.traceSafeList M bounds code s := by
  induction code generalizing s with
  | nil => exact Safety.traceSafeList_nil M bounds s
  | cons stmt rest ih =>
    refine Safety.traceSafeList_cons_intro (safe stmt List.mem_cons_self s) ?_
    intro next _
    apply ih
    intro member seen
    exact safe member (List.mem_cons_of_mem _ seen)

#axiomsClean matrixScatter_frame
#axiomsClean matrixScatter_at
#axiomsClean safe_pure_list

end VeriTile.Triton.FP.MoETopKRenorm

