import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalf0
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalfAt6
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalfAt7
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalfAt9
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalfAt10
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalfAt11
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPointerSites
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalf12
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixHalf18
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixBfloat0
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixBfloat12
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixBfloat18
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedSuffixHalfAt0
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedSuffixHalfAt2
import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedSuffixBfloatAt2
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
theorem prefixHalf_all (A : Algebra Ext) (p : Parameters) : BackendCongruent A (totalize A) (prefixHalf p) := by
  apply list_backend_congruence_of_steps
  · intro i u
    change Fin 23 at i
    fin_cases i
    · exact (prefixHalf_at_0 A p u).1
    · exact (prefixHalf_at_1 A p u).1
    · exact (prefixHalf_at_2 A p u).1
    · exact (prefixHalf_at_3 A p u).1
    · exact (prefixHalf_at_4 A p u).1
    · exact (prefixHalf_at_5 A p u).1
    · exact (prefixHalf_at_6 A p u).1
    · exact (prefixHalf_at_7 A p u).1
    · exact (prefixHalf_at_8 A p u).1
    · exact (prefixHalf_at_9 A p u).1
    · exact (prefixHalf_at_10 A p u).1
    · exact (prefixHalf_at_11 A p u).1
    · exact (prefixHalf_at_12 A p u).1
    · exact (prefixHalf_at_13 A p u).1
    · exact (prefixHalf_at_14 A p u).1
    · exact (prefixHalf_at_15 A p u).1
    · exact (prefixHalf_at_16 A p u).1
    · exact (prefixHalf_at_17 A p u).1
    · exact (prefixHalf_at_18 A p u).1
    · exact (prefixHalf_at_19 A p u).1
    · exact (prefixHalf_at_20 A p u).1
    · exact (prefixHalf_at_21 A p u).1
    · exact (prefixHalf_at_22 A p u).1
  · intro i u b
    change Fin 23 at i
    fin_cases i
    · exact (prefixHalf_at_0 A p u).2 b
    · exact (prefixHalf_at_1 A p u).2 b
    · exact (prefixHalf_at_2 A p u).2 b
    · exact (prefixHalf_at_3 A p u).2 b
    · exact (prefixHalf_at_4 A p u).2 b
    · exact (prefixHalf_at_5 A p u).2 b
    · exact (prefixHalf_at_6 A p u).2 b
    · exact (prefixHalf_at_7 A p u).2 b
    · exact (prefixHalf_at_8 A p u).2 b
    · exact (prefixHalf_at_9 A p u).2 b
    · exact (prefixHalf_at_10 A p u).2 b
    · exact (prefixHalf_at_11 A p u).2 b
    · exact (prefixHalf_at_12 A p u).2 b
    · exact (prefixHalf_at_13 A p u).2 b
    · exact (prefixHalf_at_14 A p u).2 b
    · exact (prefixHalf_at_15 A p u).2 b
    · exact (prefixHalf_at_16 A p u).2 b
    · exact (prefixHalf_at_17 A p u).2 b
    · exact (prefixHalf_at_18 A p u).2 b
    · exact (prefixHalf_at_19 A p u).2 b
    · exact (prefixHalf_at_20 A p u).2 b
    · exact (prefixHalf_at_21 A p u).2 b
    · exact (prefixHalf_at_22 A p u).2 b
theorem prefixBfloat_all (A : Algebra Ext) (p : Parameters) : BackendCongruent A (totalize A) (prefixBfloat p) := by
  apply list_backend_congruence_of_steps
  · intro i u
    change Fin 23 at i
    fin_cases i
    · exact (prefixBfloat_at_0 A p u).1
    · exact (prefixBfloat_at_1 A p u).1
    · exact (prefixBfloat_at_2 A p u).1
    · exact (prefixBfloat_at_3 A p u).1
    · exact (prefixBfloat_at_4 A p u).1
    · exact (prefixBfloat_at_5 A p u).1
    · exact (prefixHalf_at_6 A p u).1
    · exact (prefixHalf_at_7 A p u).1
    · exact (prefixBfloat_at_8 A p u).1
    · exact (prefixHalf_at_9 A p u).1
    · exact (prefixHalf_at_10 A p u).1
    · exact (prefixHalf_at_11 A p u).1
    · exact (prefixBfloat_at_12 A p u).1
    · exact (prefixBfloat_at_13 A p u).1
    · exact (prefixBfloat_at_14 A p u).1
    · exact (prefixBfloat_at_15 A p u).1
    · exact (prefixBfloat_at_16 A p u).1
    · exact (prefixBfloat_at_17 A p u).1
    · exact (prefixBfloat_at_18 A p u).1
    · exact (prefixBfloat_at_19 A p u).1
    · exact (prefixBfloat_at_20 A p u).1
    · exact (prefixBfloat_at_21 A p u).1
    · exact (prefixBfloat_at_22 A p u).1
  · intro i u b
    change Fin 23 at i
    fin_cases i
    · exact (prefixBfloat_at_0 A p u).2 b
    · exact (prefixBfloat_at_1 A p u).2 b
    · exact (prefixBfloat_at_2 A p u).2 b
    · exact (prefixBfloat_at_3 A p u).2 b
    · exact (prefixBfloat_at_4 A p u).2 b
    · exact (prefixBfloat_at_5 A p u).2 b
    · exact (prefixHalf_at_6 A p u).2 b
    · exact (prefixHalf_at_7 A p u).2 b
    · exact (prefixBfloat_at_8 A p u).2 b
    · exact (prefixHalf_at_9 A p u).2 b
    · exact (prefixHalf_at_10 A p u).2 b
    · exact (prefixHalf_at_11 A p u).2 b
    · exact (prefixBfloat_at_12 A p u).2 b
    · exact (prefixBfloat_at_13 A p u).2 b
    · exact (prefixBfloat_at_14 A p u).2 b
    · exact (prefixBfloat_at_15 A p u).2 b
    · exact (prefixBfloat_at_16 A p u).2 b
    · exact (prefixBfloat_at_17 A p u).2 b
    · exact (prefixBfloat_at_18 A p u).2 b
    · exact (prefixBfloat_at_19 A p u).2 b
    · exact (prefixBfloat_at_20 A p u).2 b
    · exact (prefixBfloat_at_21 A p u).2 b
    · exact (prefixBfloat_at_22 A p u).2 b
theorem suffixHalf_all (A : Algebra Ext) (p : Parameters) : BackendCongruent A (totalize A) (suffixHalf p) := by
  apply list_backend_congruence_of_steps
  · intro i u
    change Fin 3 at i
    fin_cases i
    · exact (suffixHalf_at_0 A p u).1
    · exact (suffixHalf_at_1 A p u).1
    · exact (suffixHalf_at_2 A p u).1
  · intro i u b
    change Fin 3 at i
    fin_cases i
    · exact (suffixHalf_at_0 A p u).2 b
    · exact (suffixHalf_at_1 A p u).2 b
    · exact (suffixHalf_at_2 A p u).2 b
theorem suffixBfloat_all (A : Algebra Ext) (p : Parameters) : BackendCongruent A (totalize A) (suffixBfloat p) := by
  apply list_backend_congruence_of_steps
  · intro i u
    change Fin 3 at i
    fin_cases i
    · exact (suffixHalf_at_0 A p u).1
    · exact (suffixBfloat_at_1 A p u).1
    · exact (suffixBfloat_at_2 A p u).1
  · intro i u b
    change Fin 3 at i
    fin_cases i
    · exact (suffixHalf_at_0 A p u).2 b
    · exact (suffixBfloat_at_1 A p u).2 b
    · exact (suffixBfloat_at_2 A p u).2 b
theorem prefix_agrees (r : Rounding) (plans : Plans) (bf16 : Bool) (p : Parameters) :
    BackendCongruent (model r plans) (old r plans) (prefixCode bf16 p) := by
  rw [old_eq]
  cases bf16
  · rw [prefixHalf_eq];exact prefixHalf_all _ _
  · rw [prefixBfloat_eq];exact prefixBfloat_all _ _

theorem suffix_agrees (r : Rounding) (plans : Plans) (bf16 : Bool) (p : Parameters) :
    BackendCongruent (model r plans) (old r plans) (suffix bf16 p) := by
  rw [old_eq]
  cases bf16
  · rw [suffixHalf_eq];exact suffixHalf_all _ _
  · rw [suffixBfloat_eq];exact suffixBfloat_all _ _
#axiomsClean prefix_agrees
#axiomsClean suffix_agrees
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
