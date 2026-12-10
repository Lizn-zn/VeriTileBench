import bench.tritonbench_g.attention_fwd_triton2.Proofs.RoundedBodySafety
import bench.tritonbench_g.attention_fwd_triton2.Proofs.RoundedEdges
import bench.support.FP.Rounded.StatementCongruence
namespace VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

private abbrev old (r : Rounding) (plans : Plans) := engine (withDot (adapted r plans) (actualDot r plans))
private abbrev Cong := @BackendCongruent Ext _
private theorem append (A B : Algebra Ext) (c d : List ComputeStmt)
    (hc : Cong A B c) (hd : Cong A B d) : Cong A B (c++d) := by
  intro s
  exact append_backend_congruence A B c d
    (fun t=>(hc t).1) (fun t=>(hd t).1) (fun b t=>(hc t).2 b) (fun b t=>(hd t).2 b) s

private theorem original_headers (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    evalOp (model r plans) none (Source.parts p).start s=evalOp (old r plans) none (Source.parts p).start s ∧
    evalOp (model r plans) none (Source.parts p).stop s=evalOp (old r plans) none (Source.parts p).stop s ∧
    evalOp (model r plans) none (Source.parts p).stride s=evalOp (old r plans) none (Source.parts p).stride s := by
  simp [Source.parts,Source.kernel,TypedSource.repaired,_attn_fwdKernel,ComputeKernel.surfaceBody,Source.counter,
    Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,evalOp_unfold,numeric,Option.bind]

private theorem original_headers_safe (r : Rounding) (plans : Plans) (p : Parameters) (bounds : RegionName→Nat) (s : State Ext) :
    (Safety.safeOp (model r plans) none bounds s (Source.parts p).start ↔ Safety.safeOp (old r plans) none bounds s (Source.parts p).start) ∧
    (Safety.safeOp (model r plans) none bounds s (Source.parts p).stop ↔ Safety.safeOp (old r plans) none bounds s (Source.parts p).stop) ∧
    (Safety.safeOp (model r plans) none bounds s (Source.parts p).stride ↔ Safety.safeOp (old r plans) none bounds s (Source.parts p).stride) := by
  simp [Source.parts,Source.kernel,TypedSource.repaired,_attn_fwdKernel,ComputeKernel.surfaceBody,Source.counter,
    Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,Safety.safeOp_unfold]

theorem source_congr (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (Source.kernel p) s=exec (old r plans) (Source.kernel p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (Source.kernel p) s ↔ TraceSafe (old r plans) bounds (Source.kernel p) s := by
  have h : Cong (model r plans) (old r plans) (Source.kernel p).surfaceBody := by
    rw [Source.source_body]
    apply append
    · apply append
      · exact fun t=>⟨original_prefix r plans p t,fun b=>original_prefix_safe r plans p t b⟩
      · apply dynamic_range_backend_congruence
        · exact list_backend_congruence_of_steps _ _ _ (fun i t=>body_steps r plans p t i) (fun i t b=>original_safe_steps r plans p t b i)
        · exact original_headers r plans p
        · exact original_headers_safe r plans p
    · exact fun t=>⟨original_tail r plans p t,fun b=>original_tail_safe r plans p t b⟩
  exact h s

#axiomsClean source_congr

end
end VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
