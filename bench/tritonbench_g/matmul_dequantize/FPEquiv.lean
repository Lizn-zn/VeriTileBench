import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.matmul_dequantize.Proofs.Support.CandidateIO

/-! Public rounded-real FP equivalence for the four dequantization kernels of the
task and their scalar-address candidates, each over its complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulDequantize.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.MatmulDequantizeWhole001
open VeriTile.Bench.Repairs.IntScaledMatmul.Revision001
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected kernel and its launch parameters. -/
inductive Selected
  | gptq (p : Candidate.First.Parameters)
  | s2 (p : Candidate.Second.Parameters)
  | dequant32 (p : Candidate.D32.Parameters)
  | dequant16 (p : Candidate.D16.Parameters)

namespace IO.FP
/-- The input, packed weight, scale and zero regions and the output of the
selected kernel. -/
def io (k : Selected) : ProgramIO Ext Ext :=
  match k with
  | .gptq p => ofMemory (FirstIO.memory (A := Ext) p)
  | .s2 p => ofMemory (SecondIO.memory (A := Ext) p)
  | .dequant32 p => ofMemory (D32IO.memory (A := Ext) p)
  | .dequant16 p => ofMemory (D16IO.memory (A := Ext) p)

/-- The existing grid conditions and separate output regions. -/
def admissible (k : Selected) (_xs : (io k).Inputs) : Prop :=
  match k with
  | .gptq p => Geometry.Valid (FirstGrid.geometry p) ∧ p.input ≠ p.output ∧
      p.weight ≠ p.output ∧ p.scale ≠ p.output ∧ p.zero ≠ p.output
  | .s2 p => Geometry.Valid (SecondGrid.geometry p) ∧ p.input ≠ p.output ∧
      p.weight ≠ p.output ∧ p.scale ≠ p.output ∧ p.zero ≠ p.output
  | .dequant32 p => Geometry.Valid (DequantGrid32.geometry p) ∧
      p.weight ≠ p.output ∧ p.scale ≠ p.output ∧ p.zero ≠ p.output
  | .dequant16 p => Geometry.Valid (DequantGrid16.geometry p) ∧
      p.weight ≠ p.output ∧ p.scale ≠ p.output ∧ p.zero ≠ p.output
end IO.FP

section
variable (p₁ : Candidate.First.Parameters) (p₂ : Candidate.Second.Parameters)
  (p₃ : Candidate.D32.Parameters) (p₄ : Candidate.D16.Parameters)

/-- The grouped GPTQ FP16 source over its complete grid. -/
def originalGptq : RoundedKernelPair.Program (IO.FP.io (.gptq p₁)) (IO.FP.admissible (.gptq p₁)) where
  launches := fun _ => [.grid (VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.source p₁)
    (Geometry.count (FirstGrid.geometry p₁))]
  outputPrecision := ((IO.FP.io (.gptq p₁)).outputs.map (·.dtype))

/-- The GPTQ candidate uses scalar addresses. -/
def candidateGptq : RoundedKernelPair.Program (IO.FP.io (.gptq p₁)) (IO.FP.admissible (.gptq p₁)) where
  launches := fun _ => [.grid (Candidate.First.source p₁) (Geometry.count (FirstGrid.geometry p₁))]
  outputPrecision := ((IO.FP.io (.gptq p₁)).outputs.map (·.dtype))

/-- The grouped S2 FP32 source over its complete grid. -/
def originalS2 : RoundedKernelPair.Program (IO.FP.io (.s2 p₂)) (IO.FP.admissible (.s2 p₂)) where
  launches := fun _ => [.grid (FPTypedSecond.source p₂) (Geometry.count (SecondGrid.geometry p₂))]
  outputPrecision := ((IO.FP.io (.s2 p₂)).outputs.map (·.dtype))

/-- The S2 candidate uses scalar addresses. -/
def candidateS2 : RoundedKernelPair.Program (IO.FP.io (.s2 p₂)) (IO.FP.admissible (.s2 p₂)) where
  launches := fun _ => [.grid (Candidate.Second.source p₂) (Geometry.count (SecondGrid.geometry p₂))]
  outputPrecision := ((IO.FP.io (.s2 p₂)).outputs.map (·.dtype))

/-- The FP32 affine dequantization source over its complete two-axis grid. -/
def originalDequant32 : RoundedKernelPair.Program (IO.FP.io (.dequant32 p₃)) (IO.FP.admissible (.dequant32 p₃)) where
  launches := fun _ => [.ofJobs (Dequant32.source p₃)
    ((List.range (Geometry.count (DequantGrid32.geometry p₃))).map (D32IO.invocation Exact.back p₃))]
  outputPrecision := ((IO.FP.io (.dequant32 p₃)).outputs.map (·.dtype))

/-- The FP32 dequantization candidate uses scalar addresses. -/
def candidateDequant32 : RoundedKernelPair.Program (IO.FP.io (.dequant32 p₃)) (IO.FP.admissible (.dequant32 p₃)) where
  launches := fun _ => [.ofJobs (Candidate.D32.source p₃)
    ((List.range (Geometry.count (DequantGrid32.geometry p₃))).map (D32IO.invocation Exact.back p₃))]
  outputPrecision := ((IO.FP.io (.dequant32 p₃)).outputs.map (·.dtype))

/-- The FP16 affine dequantization source over its complete two-axis grid. -/
def originalDequant16 : RoundedKernelPair.Program (IO.FP.io (.dequant16 p₄)) (IO.FP.admissible (.dequant16 p₄)) where
  launches := fun _ => [.ofJobs (VeriTile.Bench.TritonBenchG.MatmulDequantInt4.FPTyped.source p₄)
    ((List.range (Geometry.count (DequantGrid16.geometry p₄))).map (D16IO.invocation Exact.back p₄))]
  outputPrecision := ((IO.FP.io (.dequant16 p₄)).outputs.map (·.dtype))

/-- The FP16 dequantization candidate uses scalar addresses. -/
def candidateDequant16 : RoundedKernelPair.Program (IO.FP.io (.dequant16 p₄)) (IO.FP.admissible (.dequant16 p₄)) where
  launches := fun _ => [.ofJobs (Candidate.D16.source p₄)
    ((List.range (Geometry.count (DequantGrid16.geometry p₄))).map (D16IO.invocation Exact.back p₄))]
  outputPrecision := ((IO.FP.io (.dequant16 p₄)).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemGptq (R : Rules) : Prop :=
  originalGptq p₁ ≡[R] candidateGptq p₁

abbrev inequivalenceProblemGptq (R : Rules) : Prop := ¬ equivalenceProblemGptq p₁ R

def equivalenceProblemS2 (R : Rules) : Prop :=
  originalS2 p₂ ≡[R] candidateS2 p₂

abbrev inequivalenceProblemS2 (R : Rules) : Prop := ¬ equivalenceProblemS2 p₂ R

def equivalenceProblemDequant32 (R : Rules) : Prop :=
  originalDequant32 p₃ ≡[R] candidateDequant32 p₃

abbrev inequivalenceProblemDequant32 (R : Rules) : Prop := ¬ equivalenceProblemDequant32 p₃ R

def equivalenceProblemDequant16 (R : Rules) : Prop :=
  originalDequant16 p₄ ≡[R] candidateDequant16 p₄

abbrev inequivalenceProblemDequant16 (R : Rules) : Prop := ¬ equivalenceProblemDequant16 p₄ R

end

end
end VeriTile.Bench.Repairs.MatmulDequantize.RoundedFP
