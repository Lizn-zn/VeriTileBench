import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rbe_triton_transform.Proofs.Pair

/-! Public rounded-real FP equivalence for the rotary (RBE) transform kernel and its
mask-reuse candidate over the complete two-axis grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.RbeTritonTransform
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `q` of the two-axis grid, with fresh registers. -/
def job (kernel : ComputeKernel) (q : Nat × Nat) : Invocation Ext where
  kernel := kernel
  backend := Exact.back
  clearRegisters := Bool.true
  pids := fun d => if d = 0 then q.1 else if d = 1 then q.2 else 0

/-- Every program of the complete grid. -/
def jobs (kernel : ComputeKernel) (r : Request) : List (Invocation Ext) :=
  (Runtime.programs r).map (job kernel)

namespace IO.FP
/-- The contiguous FP32 input tensor and output tensor. -/
def io (r : Request) (X Y : RegionName) : ProgramIO Ext Ext :=
  { inputs := [⟨.fp32, [r.size], X⟩]
    outputs := [⟨.fp32, [r.size], Y⟩]
    scratch := []
    buffers := [X, Y]
    read := by
      intro i
      have h : i = 0 := Fin.eq_zero i
      subst i
      exact fun _ j => j.1.val
    inputMask := fun _ _ _ => True
    write := by
      intro o
      have h : o = 0 := Fin.eq_zero o
      subst o
      exact fun _ j => j.1.val
    outputMask := fun _ _ _ => True
    scratchWrite := fun k => Fin.elim0 k
    scratchMask := fun k => Fin.elim0 k
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing condition: distinct input and output regions. -/
def admissible (r : Request) (X Y : RegionName) (_xs : (io r X Y).Inputs) : Prop :=
  X ≠ Y
end IO.FP

section
variable (r : Request) (X Y : RegionName)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io r X Y) (IO.FP.admissible r X Y) where
  launches := fun _ => [.ofInvocations (source (parameters r X Y)) (jobs (source (parameters r X Y)) r)]
  outputPrecision := ((IO.FP.io r X Y).outputs.map (·.dtype))

/-- The candidate reuses the input masks for the output stores. -/
def candidate : RoundedKernelPair.Program (IO.FP.io r X Y) (IO.FP.admissible r X Y) where
  launches := fun _ => [.ofInvocations (maskReuse (parameters r X Y)) (jobs (maskReuse (parameters r X Y)) r)]
  outputPrecision := ((IO.FP.io r X Y).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original r X Y ≡[R] candidate r X Y

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem r X Y R

end

end
end VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.RoundedFP
