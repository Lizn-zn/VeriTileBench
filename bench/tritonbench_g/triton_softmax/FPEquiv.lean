import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.triton_softmax.Proofs.Pair

/-! Public rounded-real FP equivalence for one row program of the softmax kernel and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.SoftmaxTriton1 hiding softmax_kernel numWarps
open RawKernel
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected source kernel for these views. -/
def sourceOf (candidate : Bool) (x y : View) (B : Nat) : ComputeKernel :=
  if candidate then
    softmax_kernel_candidateKernel y.region x.region x.offset y.offset x.rowStride x.colStride
      y.rowStride y.colStride x.cols B
  else softmax_kernel y.region x.region x.offset y.offset x.rowStride x.colStride
    y.rowStride y.colStride x.cols B

/-- Row program `p`, with the grid size installed. -/
def job (kernel : ComputeKernel) (x : View) (p : Nat) : Invocation Ext where
  kernel := kernel
  backend := Exact.back
  pids := fun ax => if ax = 0 then p else 0
  numPids := some (fun ax => if ax = 0 then x.rows else 1)

namespace IO.FP
/-- The masked input row of program `p` and its output row. -/
def io (x y : View) (B p : Nat) : ProgramIO Ext Ext :=
  { inputs := [⟨.real, [B], x.region⟩]
    outputs := [⟨.real, [B], y.region⟩]
    scratch := []
    buffers := [x.region, y.region]
    read := by
      intro k _
      have hk : k = (0 : Fin 1) := @Subsingleton.elim (Fin 1) inferInstance k 0
      subst k
      exact fun i => x.index p i.1.val
    inputMask := by
      intro k _
      have hk : k = (0 : Fin 1) := @Subsingleton.elim (Fin 1) inferInstance k 0
      subst k
      exact fun i => i.1.val < x.cols
    write := by
      intro k _
      have hk : k = (0 : Fin 1) := @Subsingleton.elim (Fin 1) inferInstance k 0
      subst k
      exact fun i => y.index p i.1.val
    outputMask := by
      intro k _
      have hk : k = (0 : Fin 1) := @Subsingleton.elim (Fin 1) inferInstance k 0
      subst k
      exact fun i => i.1.val < x.cols
    scratchWrite := fun i => i.elim0
    scratchMask := fun i => i.elim0
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing conditions: matching shapes, injective output view, a positive
block covering the columns, and an in-range row. -/
def admissible (x y : View) (B p : Nat) (_xs : (io x y B p).Inputs) : Prop :=
  (y.rows = x.rows ∧ y.cols = x.cols) ∧ y.Injective ∧ 0 < B ∧ x.cols ≤ B ∧ p < x.rows
end IO.FP

section
variable (x y : View) (B p : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io x y B p) (IO.FP.admissible x y B p) where
  launches := fun _ => KernelLaunch.each [job (sourceOf Bool.false x y B) x p]
  outputPrecision := ((IO.FP.io x y B p).outputs.map (·.dtype))

/-- The candidate commutes the integer input-row multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io x y B p) (IO.FP.admissible x y B p) where
  launches := fun _ => KernelLaunch.each [job (sourceOf Bool.true x y B) x p]
  outputPrecision := ((IO.FP.io x y B p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original x y B p ≡[R] candidate x y B p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem x y B p R

end

end
end VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP
