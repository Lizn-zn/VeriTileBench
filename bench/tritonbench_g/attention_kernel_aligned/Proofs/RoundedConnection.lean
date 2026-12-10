import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixSuffixAgreement
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedInner
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem code_agrees (r : Rounding) (plans : Plans) (bf16 : Bool) (p : Parameters) :
    BackendCongruent (model r plans) (old r plans) (Pair.originalKernel bf16 p).surfaceBody := by
  have shape : (Pair.originalKernel bf16 p).surfaceBody = prefixCode bf16 p ++
      [.forRangeDyn "start_n" (.ref .nat [] "lo") (.ref .nat [] "hi") (.constNat p.blockN) (inner bf16 p)] ++ suffix bf16 p := by
    cases bf16
    · exact Source.source_decomposition p
    · exact BF16.Source.source_decomposition p
  rw [shape]
  have middle := dynamic_range_backend_congruence (model r plans) (old r plans)
    "start_n" (.ref .nat [] "lo") (.ref .nat [] "hi") (.constNat p.blockN) (inner bf16 p)
    (inner_agrees r plans bf16 p)
    (fun s=>⟨rfl,rfl,rfl⟩) (fun b s=>by simp only [Safety.safeOp_unfold,and_self])
  have first := append_backend_congruence (model r plans) (old r plans)
    (prefixCode bf16 p) _ (fun s=>(prefix_agrees r plans bf16 p s).1) (fun s=>(middle s).1)
    (fun b s=>(prefix_agrees r plans bf16 p s).2 b) (fun b s=>(middle s).2 b)
  exact fun s=>append_backend_congruence (model r plans) (old r plans) _ (suffix bf16 p)
    (fun t=>(first t).1) (fun t=>(suffix_agrees r plans bf16 p t).1)
    (fun b t=>(first t).2 b) (fun b t=>(suffix_agrees r plans bf16 p t).2 b) s

theorem actual_run (r : Rounding) (plans : Plans) (bf16 cand : Bool) (p : Parameters) (s : State Ext) :
  exec (model r plans) (if cand then Pair.candidateKernel bf16 p else Pair.originalKernel bf16 p) s =
    exec (old r plans) (Pair.originalKernel bf16 p) s := by
  cases cand
  · exact (code_agrees r plans bf16 p s).1
  · change run (model r plans) (Pair.candidateKernel bf16 p).surfaceBody s=_
    rw [Pair.kernel_run (model r plans) bf16 p s]
    exact (code_agrees r plans bf16 p s).1

theorem actual_safe (r : Rounding) (plans : Plans) (bf16 cand : Bool) (p : Parameters) (s : State Ext) (b : RegionName→Nat) :
    TraceSafe (model r plans) b (if cand then Pair.candidateKernel bf16 p else Pair.originalKernel bf16 p) s ↔
      TraceSafe (old r plans) b (Pair.originalKernel bf16 p) s := by
  cases cand
  · exact (code_agrees r plans bf16 p s).2 b
  · exact (Pair.kernel_safe (model r plans) bf16 p b s).trans ((code_agrees r plans bf16 p s).2 b)

#axiomsClean code_agrees
#axiomsClean actual_run
#axiomsClean actual_safe
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
