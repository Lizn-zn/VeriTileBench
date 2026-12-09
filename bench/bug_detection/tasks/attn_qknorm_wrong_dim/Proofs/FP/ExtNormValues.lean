import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.QKNormDimension.ExtNormValues
set_option autoImplicit false
/-! Normalised queries and keys of head 0 on the counterexample memory, in the
backend that keeps fp32 arithmetic exact and rounds everything else to nearest.

Query row 1 of head 0 holds `1024` in lanes 0 and 1; key column 1 of head 0
holds `1024` in lanes 0 and 2; every other query and key element is zero, and
both weight vectors are `2`. The original divides the sum of squares `2^21` by
the head width `128` and normalises those lanes to `1024 · 2^-7 · 2 = 16`. The
candidate divides by all `2048` lanes of the row and normalises them to
`1024 · 2^-5 · 2 = 64`. -/
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (roundP_at)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### Loaded tiles -/

/-! ### Sums of squares -/

theorem sq1024 : back.binary (some .fp32) .real .mul (Ext.fin 1024) (Ext.fin 1024) = Ext.fin (2^20) := by
  rw [back_mul]; norm_num

/-! ### Reciprocal square roots -/

/-! ### Normalised tiles -/

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

