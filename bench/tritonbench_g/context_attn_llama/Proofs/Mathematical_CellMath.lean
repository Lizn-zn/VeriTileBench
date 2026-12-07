import bench.tritonbench_g.context_attn_llama.Proofs.Sources.Mathematical_Formula
import bench.support.FP.Lemmas.TritonDSL.Memory
import bench.support.FP.Lemmas.TritonDSL.OpEval
import bench.support.FP.Lemmas.OnlineSoftmax.RegisterSteps
import bench.support.FP.Lemmas.TritonDSL.TraceSafety
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt
import bench.support.FP.Lemmas.Numerics.Sums
namespace VeriTile.Bench.TritonBenchG.ContextAttnLlama.CellMath
open VeriTile.Triton
open VeriTile.Bench.TritonBenchG.ContextAttnBloom.Math
open scoped BigOperators
noncomputable section
alias ctxg_reduceMaxDrop_data_row := VeriTile.Bench.Lemmas.OnlineSoftmax.reduceMaxDrop_row

alias ctxg_exp2_some := VeriTile.Bench.Lemmas.TritonDSL.uop_exp2_cell

alias ctxg_withBot_sum_some := VeriTile.Bench.Lemmas.Numerics.withBot_sum_some

alias ctxg_realExp2_eq_some_unbotD := VeriTile.Bench.Lemmas.OnlineSoftmax.realExp2_eq_some_unbotD

alias ctxg_mij_max := VeriTile.Bench.Lemmas.OnlineSoftmax.select_gt_max_cell

/-- A `dot` row over all `K` keys when both factors are all-`some` (shape-generic
over `[M, K] · [K, N]`). -/
theorem ctxg_dot_row {M K N : Nat} (p : Tile .real [M, K]) (v : Tile .real [K, N])
    (r : Fin M) (d : Fin N) (fp fv : Fin K → ℝ)
    (hp : ∀ jL : Fin K, p.data (r, jL, PUnit.unit) = some (fp jL))
    (hv : ∀ jL : Fin K, v.data (jL, d, PUnit.unit) = some (fv jL)) :
    (Tile.dot [] p v).data (r, d, PUnit.unit) = some (Finset.univ.sum fun jL : Fin K => fp jL * fv jL) := by
  rw [Tile.dot_nil_data]
  rw [show (@Finset.sum (Fin K) (WithBot ℝ) _ Finset.univ
        (fun k => Option.map₂ (· * ·) (p.data (r, k, PUnit.unit)) (v.data (k, d, PUnit.unit))))
      = @Finset.sum (Fin K) (WithBot ℝ) _ Finset.univ (fun k => (some (fp k * fv k) : WithBot ℝ))
      from Finset.sum_congr rfl (fun k _ => by rw [hp k, hv k]; rfl)]
  exact ctxg_withBot_sum_some _

alias ctx_qk_sub_mij_cell := VeriTile.Bench.Lemmas.OnlineSoftmax.qk_sub_m_ij_cell


#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TritonBenchG.ContextAttnLlama.CellMath
