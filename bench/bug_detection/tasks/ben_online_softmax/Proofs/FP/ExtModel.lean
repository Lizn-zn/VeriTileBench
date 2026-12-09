import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtSource
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.DenseTile

/-! The `ben_online_softmax` pair run in the backend that keeps fp32
arithmetic exact and rounds everything else to nearest. The algebra parameter
`rest` is kept so the stage files read as in the word model; every stage runs
`VeriTile.Bench.RoundedExt.Single.back`. -/
namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section

def profile (_rest : Algebra Ext) : Algebra Ext := VeriTile.Bench.RoundedExt.Single.back

/-- The product of two real-typed tiles (`tl.dot` on fp32 operands). -/
def dot32 {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    Values Ext .real [m,n] :=
  (VeriTile.Bench.RoundedExt.Single.back.dot (some .fp32) (batch := []) a b).getD fun _ => Ext.nan

theorem dot32_available (rest : Algebra Ext) {m k n : Nat}
    (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    (profile rest).dot (some .fp32) (batch:=[]) a b=some (dot32 a b) := by
  have present : (VeriTile.Bench.RoundedExt.Single.back.dot (some .fp32) (batch := []) a b).isSome =
      Bool.true := by
    simp [VeriTile.Bench.RoundedExt.Single.back, FP.ScalarReduction.algebra,
      VeriTile.Bench.RoundedExt.algebraOf, VeriTile.Bench.RoundedExt.dotSpec, VeriTile.Bench.RoundedExt.format]
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp present
  simp [profile, dot32, hv]

def dot16 (_rest : Algebra Ext) : OnExt.DotOracle := VeriTile.Bench.RoundedExt.Single.dot

theorem dot16_available (rest : Algebra Ext) : OnExt.DotSupport (profile rest) (dot16 rest) :=
  fun p _ _ _ a b => VeriTile.Bench.RoundedExt.Single.dot_supported p a b

theorem read_written {α : Type} [Inhabited α] (dtype : TileDType) (a : FP.Structural.Value α dtype) :
    (Cell.mk dtype a).read dtype=a := by simp [Cell.read]

end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
