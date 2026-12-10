import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedBodySafety
import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedEdges
import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedEdgeSafety
import bench.support.FP.Rounded.LoopCongruence
import bench.support.FP.Rounded.StatementCongruence
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt ChunkDeltaFwd
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 32000

private theorem append (A B : Algebra Ext) (xs ys : List ComputeStmt) (hx : BackendCongruent A B xs)
    (hy : BackendCongruent A B ys) : BackendCongruent A B (xs++ys) :=
  fun s=>append_backend_congruence A B xs ys (fun t=>(hx t).1) (fun t=>(hy t).1)
    (fun b t=>(hx t).2 b) (fun b t=>(hy t).2 b) s

private theorem loop_congr (A B : Algebra Ext) (idx : RegName) (n : Nat) (body : List ComputeStmt) (h : BackendCongruent A B body) :
    BackendCongruent A B [.forLoop idx n body] :=
  fun s=>counted_loop_backend_congruence A B idx n body (fun t=>(h t).1) (fun b t=>(h t).2 b) s

/-- Connect both actual nested counted ranges, casts and the two IEEE dot calls
to the previous generic source execution and safety proof. -/
theorem source_congr (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (kernel p) s=exec (old r plans) (kernel p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (kernel p) s ↔ TraceSafe (old r plans) bounds (kernel p) s := by
  have h : BackendCongruent (model r plans) (old r plans) (kernel p).surfaceBody := by
    rw [outer_parts]
    apply append
    · apply append
      · exact fun t=>⟨outer_prefix_run r plans p t,fun b=>outer_prefix_safe r plans p t b⟩
      · apply loop_congr
        rw [inner_parts]
        apply append
        · apply append
          · exact fun t=>⟨inner_prefix_run r plans p t,fun b=>inner_prefix_safe r plans p t b⟩
          · apply loop_congr
            exact list_backend_congruence_of_steps _ _ _ (fun i t=>body_step r plans p t i)
              (fun i t b=>body_safe_step r plans p t b i)
        · exact fun t=>⟨inner_tail_run r plans p t,fun b=>inner_tail_safe r plans p t b⟩
    · exact fun t=>⟨outer_tail_run r plans p t,fun b=>outer_tail_safe r plans p t b⟩
  exact h s

#axiomsClean source_congr
end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
