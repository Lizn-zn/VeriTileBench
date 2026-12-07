import bench.tritonbench_g.rmsnorm_fused_llama.Proofs.Mathematical_Candidate
import bench.support.FP.Lemmas.TritonDSL.TraceSafety

namespace VeriTile.Bench.TritonBenchG.RmsnormFusedLlama
open VeriTile.Triton
set_option maxHeartbeats 2000000

namespace Safety

alias append_iff := VeriTile.Bench.Lemmas.TritonDSL.traceSafeListR_append_iff

theorem prefix_exec (Y : RegionName) (stride : Nat) (eps : ℝ) (s : BlockState) :
    stepStmts (pointerPrefix Bool.true Y stride eps) s = stepStmts (pointerPrefix Bool.false Y stride eps) s := by
  simp [pointerPrefix, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, NumericDType.mul, Nat.mul_comm]

theorem typed_safe_iff (bounds : RegionBounds) (v : Bool)
    (X Y W : RegionName) (stride N B : Nat) (eps : ℝ) (s : BlockState) :
    (typedKernel v X Y W stride N B eps).eraseDType.toAlgKernel.TraceSafeR .triv bounds s ↔
      (mathSource X Y W stride N B eps).toAlgKernel.TraceSafeR .triv bounds s := by
  rw [typed_projection]
  cases v
  · rfl
  · change (mathKernel Bool.true X Y W stride N B eps).TraceSafeR .triv bounds s ↔
      (mathKernel Bool.false X Y W stride N B eps).TraceSafeR .triv bounds s
    unfold Kernel.TraceSafeR
    rw [← List.take_append_drop 3 (mathKernel Bool.true X Y W stride N B eps).body,
      ← List.take_append_drop 3 (mathKernel Bool.false X Y W stride N B eps).body]
    have ht : (mathKernel Bool.true X Y W stride N B eps).body.drop 3 =
        (mathKernel Bool.false X Y W stride N B eps).body.drop 3 := tail_source X Y W stride N B eps
    rw [prefix_source, prefix_source, ht, append_iff, append_iff, prefix_exec]
    have hp (v : Bool) (t : BlockState) : Stmt.TraceSafeListR .triv bounds (pointerPrefix v Y stride eps) t := by
      cases v <;> simp [pointerPrefix, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
        stepStmtR_triv, stepStmt, evalOp.eq_def]
    simp only [hp, true_and]

end Safety

#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Bench.TritonBenchG.RmsnormFusedLlama
