import bench.tritonbench_g.vector_addition.FPEquiv
import bench.tritonbench_g.vector_addition.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.MaskedBinaryAdd

namespace VeriTile.Bench.Repairs.VectorAddition.Contiguous.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- Both actual sources are instances of the masked FP32 binary-add proof
template. The complete IO, both kernels, their tags and launch are checked
definitionally by the bridge. Extended-real addition is commutative even
on non-finite values; rounding is applied to the same exact result. -/
specification equivalence (n : Nat) (R : Rules) : original n ≡[R] candidate n :=
  RoundedKernelPair.of_strict_on R.assumptions (original n) (candidate n)
    (kp := MaskedBinaryAdd.originalKernel n blockSize)
    (kq := MaskedBinaryAdd.commutedKernel n blockSize)
    rfl rfl rfl MaskedBinaryAdd.Good MaskedBinaryAdd.roundedGood
    (fun M good allowed => MaskedBinaryAdd.agree M good n blockSize allowed)

theorem legal_inputs (n : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n).Inputs,
      IO.FP.admissible n vals ∧ StandardInputs (IO.FP.io Ext n) vals ∧
      ∃ bounds s, (IO.FP.io Ext n).InBounds bounds vals ∧
        (IO.FP.io Ext n).InputCells vals s :=
  MaskedBinaryAdd.legal_inputs n blockSize

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.VectorAddition.Contiguous.RoundedFP
