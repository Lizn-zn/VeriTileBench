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
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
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
end VeriTile.Triton.FP.MoETopKRenorm.OnN

