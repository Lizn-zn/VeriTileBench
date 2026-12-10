import bench.tritonbench_g.destindex_copy.FPEquiv
import bench.tritonbench_g.destindex_copy_kv1.Proofs.FPEquiv
namespace VeriTile.Bench.Repairs.DestindexCopy.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
specification equivalence (c : Config) (R : Rules) : original c ≡[R] candidate c := by
  exact DestindexCopyKv1.RoundedFP.equivalence c R

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (⟨1,1,1,1,1⟩ : Config)).Inputs,
      IO.FP.admissible ⟨1,1,1,1,1⟩ vals ∧ StandardInputs (IO.FP.io ⟨1,1,1,1,1⟩) vals ∧
      ∃ bounds s, (IO.FP.io ⟨1,1,1,1,1⟩).InBounds bounds vals ∧ (IO.FP.io ⟨1,1,1,1,1⟩).InputCells vals s := by
  exact DestindexCopyKv1.RoundedFP.legal_inputs
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.DestindexCopy.RoundedFP
