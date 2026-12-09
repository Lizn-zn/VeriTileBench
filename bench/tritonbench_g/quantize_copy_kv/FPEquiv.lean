import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.quantize_copy_kv.Proofs.ProgramEquivalence
import bench.tritonbench_g.quantize_copy_kv.IO

/-! Public rounded-real FP equivalence for the KV quantize-and-copy kernel and its
index-commuted candidate over every token.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The destination metadata holds the host's destination of every token. -/
def Destinations (p : Parameters) (count : Nat) (dest : Nat → Nat)
    (xs : Interface.Inputs Ext p count) : Prop :=
  ∀ t : Fin count, xs ⟨0, by simp [Interface.inputs]⟩ (t, PUnit.unit) = (dest t.val : Int)

/-- One program per token. -/
def jobs (version : Bool) (p : Parameters) (count : Nat) : List (Invocation Ext) :=
  (List.range count).map
    (Interface.invocation Exact.back (fun _ => 0) (fun _ _ => Bool.false) p version)

namespace IO.FP
/-- The destination metadata and input rows, and the int8 codes and FP16 scales
at each token's destination. -/
def io (p : Parameters) (count : Nat) (dest : Nat → Nat) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext p count dest)

/-- The existing conditions: positive width, covered heads, distinct destinations,
and metadata that records them. -/
def admissible (p : Parameters) (count : Nat) (dest : Nat → Nat) (xs : (io p count dest).Inputs) : Prop :=
  0 < p.width ∧ p.heads ≤ p.height ∧
    (∀ a b, a < count → b < count → dest a = dest b → a = b) ∧
    Destinations p count dest xs
end IO.FP

section
variable (p : Parameters) (count : Nat) (dest : Nat → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p count dest) (IO.FP.admissible p count dest) where
  launches := fun _ => [.ofInvocations (kernel Bool.false p) (jobs Bool.false p count)]
  outputPrecision := ((IO.FP.io p count dest).outputs.map (·.dtype))

/-- The candidate commutes one integer address product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p count dest) (IO.FP.admissible p count dest) where
  launches := fun _ => [.ofInvocations (kernel Bool.true p) (jobs Bool.true p count)]
  outputPrecision := ((IO.FP.io p count dest).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p count dest ≡[R] candidate p count dest

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p count dest R

end

end
end VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP
