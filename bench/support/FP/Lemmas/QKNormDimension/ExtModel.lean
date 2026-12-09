import bench.support.FP.Rounded.SingleRows
import bench.support.FP.DenseTile
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.Model
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.QKNormDimension.ExtSource
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
/-! The attention pair of `attn_qknorm_wrong_dim` run in the backend that keeps
fp32 arithmetic exact and rounds everything else to nearest. The algebra
parameter `rest` is kept so the stage files read as in the word model; every
stage runs `VeriTile.Bench.RoundedExt.Single.back`. -/
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section

abbrev p32 : Option ComputeDType := some .fp32

def profile (_rest : Algebra Ext) : Algebra Ext := VeriTile.Bench.RoundedExt.Single.back

def dot (_rest : Algebra Ext) : OnExt.DotOracle := VeriTile.Bench.RoundedExt.Single.dot

theorem dot_supported (rest : Algebra Ext) : OnExt.DotSupport (profile rest) (dot rest) :=
  fun p _ _ _ a b => VeriTile.Bench.RoundedExt.Single.dot_supported p a b

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

