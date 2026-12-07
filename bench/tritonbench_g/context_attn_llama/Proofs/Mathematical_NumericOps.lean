import VeriTile.Triton.Semantics
import VeriTile.Meta.StatementAudit
import bench.support.FP.Lemmas.TritonDSL.Memory
import bench.support.FP.Lemmas.TritonDSL.OpEval
import bench.support.FP.Lemmas.OnlineSoftmax.RegisterSteps
namespace VeriTile.Bench.TritonBenchG.ContextAttnLlama.NumericOps
open VeriTile.Triton
set_option linter.unusedSimpArgs false
noncomputable section
alias ctxQk_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.qk_dot_eval

/-- Axis-1 `expandDim` over a `real` register (`m_ij[:, None]`/`alpha[:, None]`),
explicit `[M,1]` result shape so `erw` matches past the proof-irrelevant axis. -/
@[simp] theorem ctx_evalOp_expandDim_one_real {M : Nat} (name : RegName) (s : BlockState) :
    @evalOp .real [M, 1] (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] name)) s =
      (s.regs .real [M] name).bind (fun v =>
        some ({ data := fun i : TileIndex [M, 1] => v.data (i.1, PUnit.unit) } : Tile .real [M, 1])) := by
  unfold evalOp; simp [Tile.expandDim]; rfl

alias ctxMij_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.m_ij_eval

/-- `qk -= m_ij[:, None]` eval. -/
theorem ctxQk2_op_eval {BM BN : Nat} (s : BlockState) (qkfull : Tile .real [BM, BN]) (mij : Tile .real [BM])
    (hqk : s.regs .real [BM, BN] "qk" = some qkfull) (hmij : s.regs .real [BM] "m_ij" = some mij) :
    evalOp (Op.sub .real Broadcast.nil.consR.consSame (Op.ref .real [BM, BN] "qk")
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [BM] "m_ij"))) s
      = some (Tile.bop NumericDType.real.sub Broadcast.nil.consR.consSame qkfull
          (Tile.expandDim ⟨1, by simp⟩ mij)) := by
  have hexp : @evalOp TileDType.real [BM, 1] (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [BM] "m_ij")) s
      = some (Tile.expandDim ⟨1, by simp⟩ mij) := by erw [ctx_evalOp_expandDim_one_real, hmij]; rfl
  rw [evalOp_sub]
  simp only [evalOp_ref, hqk, hexp, Option.bind_eq_bind, Option.bind_some]
  rfl

alias ctxP_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.p_exp2_eval

alias ctxLij_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.l_ij_eval

alias ctxAlpha_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.alpha_eval

alias ctxLi_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.l_i_update_eval

/-- `acc *= alpha[:, None]` eval. -/
theorem ctxAcc1_op_eval {BM D : Nat} (s : BlockState) (acctile : Tile .real [BM, D]) (alpha : Tile .real [BM])
    (hacc : s.regs .real [BM, D] "acc" = some acctile) (ha : s.regs .real [BM] "alpha" = some alpha) :
    evalOp (Op.mul .real Broadcast.nil.consR.consSame (Op.ref .real [BM, D] "acc")
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [BM] "alpha"))) s
      = some (Tile.bop NumericDType.real.mul Broadcast.nil.consR.consSame acctile
          (Tile.expandDim ⟨1, by simp⟩ alpha)) := by
  have hexp : @evalOp TileDType.real [BM, 1] (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [BM] "alpha")) s
      = some (Tile.expandDim ⟨1, by simp⟩ alpha) := by erw [ctx_evalOp_expandDim_one_real, ha]; rfl
  rw [evalOp_mul]; simp only [evalOp_ref, hacc, hexp, Option.bind_eq_bind, Option.bind_some]; rfl

alias ctxAcc2_op_eval := VeriTile.Bench.Lemmas.OnlineSoftmax.acc_update_eval

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Bench.TritonBenchG.ContextAttnLlama.NumericOps
