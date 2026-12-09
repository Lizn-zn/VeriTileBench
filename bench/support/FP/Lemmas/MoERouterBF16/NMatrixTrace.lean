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
def matrixScatter {rows cols : Nat} (r : RegionName)
    (values : TileIndex [rows, cols] → Cell Ext) (s : State Ext) : State Ext :=
  (TileShape.allIndices [rows, cols]).foldl
    (fun t i => t.write r (i.1.val * cols + i.2.1.val) (values i)) s

theorem matrixScatter_frame {rows cols : Nat} {r q : RegionName}
    (values : TileIndex [rows, cols] → Cell Ext) (s : State Ext)
    (off : Nat) (different : q ≠ r) :
    (matrixScatter r values s).mem q off = s.mem q off :=
  DenseTile.matrix_frame rows cols r values s q off (Or.inl different)

theorem matrixScatter_at {rows cols : Nat} (r : RegionName)
    (values : TileIndex [rows, cols] → Cell Ext) (s : State Ext)
    (row : Fin rows) (col : Fin cols) :
    (matrixScatter r values s).mem r (row.val * cols + col.val) =
      values (row, col, PUnit.unit) := by
  simpa only [matrixScatter, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
    DenseTile.read [rows, cols] r values s (row, col, PUnit.unit)

end VeriTile.Triton.FP.MoETopKRenorm.OnN

