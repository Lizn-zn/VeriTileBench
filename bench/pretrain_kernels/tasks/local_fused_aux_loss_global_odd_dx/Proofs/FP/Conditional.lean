import bench.pretrain_kernels.tasks.local_fused_aux_loss_global_odd_dx.FPEquiv
import bench.pretrain_kernels.tasks.local_fused_aux_loss_global_odd_dx.Contract
import bench.bug_detection.RoundedStrictBridge
import bench.support.FP.AuxLossBackward
import bench.support.FP.SingleLaunch
import bench.support.FP.Lemmas.MoEAuxGradient.Normalized

namespace VeriTile.Bench.PretrainKernels.local_fused_aux_loss_global_odd_dx.Conditional
open VeriTile Triton FP.Structural
open VeriTile.Bench.SingleLaunch VeriTile.Bench.RoundedExt
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 5000000

private theorem original_instance : Kernels.original = FP.AuxLossBackward.originalSource "input0" "input1" "vmul_2" "vmul_3" "out" 128 65664 0.000000012666132155889689 := rfl
private theorem candidate_instance : Kernels.candidate = FP.AuxLossBackward.candidateSource "input0" "input1" "candidate_vaux_backward" "out" 513 128 65664 0.000000012666132155889689 := rfl
private theorem io_instance (α : Type) : IO.FP.io α = FP.AuxLossBackward.io α 513 128 65664 "input0" "input1" "vmul_2" "vmul_3" "candidate_vaux_backward" "out" := rfl
private alias normalized := VeriTile.Bench.Lemmas.MoEAuxGradient.normalized_513_128_65664

/-- The actual two sources agree under the storage interpretation that makes
FP32 loads and same-format casts identity operations. The two multiplications
remain opaque and occur in the same order. This is a conditional model result,
not the rounded-real public equivalenceProblem. -/
theorem conditional_agree {α : Type} [Inhabited α] (rest : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original (FP.Software.fp32Storage rest)
        fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate (FP.Software.fp32Storage rest)
        fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.AuxLossBackward.equivalent rest 513 128 65664 0.000000012666132155889689
    (by decide) normalized "input0" "input1" "vmul_2" "vmul_3"
    "candidate_vaux_backward" "out" (by decide)
    (fun vals => IO.FP.admissible vals ∧ Allowed vals)

/-- The extra condition is exactly transparency of the FP32 storage
operations specified by `fp32Storage`: fp32Load is identity, as is a
real-to-real cast, while the remaining primitives are unchanged. -/
def StorageTransparent (r : Rounding) : Prop :=
  ∀ plans, FP.Software.fp32Storage (RoundedKernelPair.backend r plans) =
    RoundedKernelPair.backend r plans

/-- Conditional result for the actual public Pair, with the same StandardInputs,
IO, and launch semantics. The condition is on the rounding, not on equality of
the programs. The ordinary public equivalenceProblem is left unchanged. -/
theorem rounded_agree :
    (original.pair candidate).EquivalentFor (fun r => AdmitsTable r ∧ StorageTransparent r) := by
  refine Pair.equivalentFor_of_single _ Kernels.original Kernels.candidate
    (fun _ => rfl) (fun _ => rfl) ?_
  intro r ok plans vals adm std bounds inb s cells
  have h := conditional_agree (RoundedKernelPair.backend r plans) (StandardInputs (IO.FP.io Ext))
  rw [ok.2 plans] at h
  obtain ⟨sp, sq, a, b, ha, hb, out, fa, fb⟩ :=
    h vals ⟨adm,std⟩ bounds inb s cells
  exact ⟨sp, sq, a, b, ha, hb, out, fa, fb⟩

#axiomsClean rounded_agree

#axiomsClean original_instance
#axiomsClean candidate_instance
#axiomsClean io_instance
#axiomsClean conditional_agree
end
end VeriTile.Bench.PretrainKernels.local_fused_aux_loss_global_odd_dx.Conditional
