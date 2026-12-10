import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedBodySafety
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedPrefixSteps
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedPrefixSafety
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedMiddleSteps
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedMiddleSafety
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedTailSteps
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedTailSafety
import bench.support.FP.Rounded.StatementCongruence
namespace VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000

private theorem append (A B : Algebra Ext) (xs ys : List ComputeStmt) (hx : BackendCongruent A B xs)
    (hy : BackendCongruent A B ys) : BackendCongruent A B (xs++ys) :=
  fun s=>append_backend_congruence A B xs ys (fun t=>(hx t).1) (fun t=>(hy t).1)
    (fun b t=>(hx t).2 b) (fun b t=>(hy t).2 b) s

private theorem ranges (r : Rounding) (plans : Plans) (p : Parameters) (phase : Bool) :
    BackendCongruent (model r plans) (old r plans)
      [if phase then secondStatement p else firstStatement p] := by
  cases phase
  · unfold firstStatement
    simp only [Bool.false_eq_true,if_false]
    apply dynamic_range_backend_congruence
    · exact list_backend_congruence_of_steps _ _ _ (fun i t=>body_step r plans p Bool.false t i)
        (fun i t b=>body_safe_step r plans p Bool.false t b i)
    · intro s
      simp [Source.parts,Source.kernel,TypedSource._attn_fwdKernel,ComputeKernel.surfaceBody,
        Triton.Source.dynamicRange?,Option.map,Option.getD,evalOp_unfold]
    · intro bounds s
      simp [Source.parts,Source.kernel,TypedSource._attn_fwdKernel,ComputeKernel.surfaceBody,
        Triton.Source.dynamicRange?,Option.map,Option.getD,Safety.safeOp_unfold]
  · unfold secondStatement
    simp only [if_true]
    apply dynamic_range_backend_congruence
    · exact list_backend_congruence_of_steps _ _ _ (fun i t=>body_step r plans p Bool.true t i)
        (fun i t b=>body_safe_step r plans p Bool.true t b i)
    · intro s
      simp [Source.diagonal,Source.kernel,TypedSource._attn_fwdKernel,ComputeKernel.surfaceBody,
        Triton.Source.dynamicRange?,Option.map,Option.getD,evalOp_unfold]
    · intro bounds s
      simp [Source.diagonal,Source.kernel,TypedSource._attn_fwdKernel,ComputeKernel.surfaceBody,
        Triton.Source.dynamicRange?,Option.map,Option.getD,Safety.safeOp_unfold]

theorem source_congr (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (Source.kernel p) s=exec (old r plans) (Source.kernel p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (Source.kernel p) s ↔ TraceSafe (old r plans) bounds (Source.kernel p) s := by
  have h : BackendCongruent (model r plans) (old r plans) (Source.kernel p).surfaceBody := by
    rw [source_body]
    apply append
    · apply append
      · apply append
        · apply append
          · exact list_backend_congruence_of_steps _ _ _ (fun i t=>prefix_step r plans p t i)
              (fun i t b=>prefix_safe_step r plans p t b i)
          · exact ranges r plans p Bool.false
        · exact list_backend_congruence_of_steps _ _ _ (fun i t=>middle_step r plans p t i)
            (fun i t b=>middle_safe_step r plans p t b i)
      · exact ranges r plans p Bool.true
    · exact list_backend_congruence_of_steps _ _ _ (fun i t=>tail_step r plans p t i)
        (fun i t b=>tail_safe_step r plans p t b i)
  exact h s
#axiomsClean source_congr
end
end VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
