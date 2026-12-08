import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rmsnorm_fused_llama.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for the complete fused RMSNorm row grid and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The row-major input and weight and the row-major output (as in the earlier native IO). -/
def io (X Y W : RegionName) (rows columns : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := [⟨.real, [rows, columns], X⟩, ⟨.real, [columns], W⟩]
      outputs := [⟨.real, [rows, columns], Y⟩]
      scratch := []
      buffers := [X, W, Y]
      read := fun i => Fin.cases (fun _ j => j.1.val*columns+j.2.1.val)
        (Fin.cases (fun _ j => j.1.val) (fun i => Fin.elim0 i)) i
      inputMask := fun _ _ _ => True
      write := fun o => Fin.cases (fun _ j => j.1.val*columns+j.2.1.val) (fun i => Fin.elim0 i) o
      outputMask := fun _ _ _ => True
      scratchWrite := fun i => Fin.elim0 i
      scratchMask := fun i => Fin.elim0 i }

/-- The existing conditions: a positive width within the block, and input and weight
regions separate from the output. -/
def admissible (X Y W : RegionName) (rows columns : Nat) (_xs : (io X Y W rows columns).Inputs) : Prop :=
  0 < columns ∧ columns ≤ 16384 ∧ X ≠ Y ∧ W ≠ Y
end IO.FP

section
variable (X Y W : RegionName) (rows columns : Nat) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io X Y W rows columns) (IO.FP.admissible X Y W rows columns) where
  launches := fun _ => [.ofInvocations (NativeIO.source Bool.false X Y W columns 16384)
      (NativeIO.schedule Exact.back Bool.false X Y W rows columns 16384 eps rows)]
  outputPrecision := ((IO.FP.io X Y W rows columns).outputs.map (·.dtype))

/-- The candidate commutes an integer pointer product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io X Y W rows columns) (IO.FP.admissible X Y W rows columns) where
  launches := fun _ => [.ofInvocations (NativeIO.source Bool.true X Y W columns 16384)
      (NativeIO.schedule Exact.back Bool.true X Y W rows columns 16384 eps rows)]
  outputPrecision := ((IO.FP.io X Y W rows columns).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original X Y W rows columns eps ≡[R] candidate X Y W rows columns eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem X Y W rows columns eps R

end

end
end VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP
