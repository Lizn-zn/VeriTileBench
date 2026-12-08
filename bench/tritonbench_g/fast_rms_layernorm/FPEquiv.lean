import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.fast_rms_layernorm.Proofs.IOPair

/-! Public rounded-real FP equivalence for the complete RMS-layernorm forward or backward
host schedule and its row-index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.FastRmsLayernorm.NativeGraph
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- `count` programs on every axis with ids `0, …, count - 1`, fresh registers and
the given scalar arguments. -/
def rows (k : ComputeKernel) (count : Nat) (arguments : List (RegisterBinding Ext) := []) :
    KernelLaunch :=
  ⟨k, (List.finRange count).map fun i =>
    { arguments := arguments, clearRegisters := Bool.true, pids := fun _ => i.val,
      numPids := some fun _ => count }⟩

/-- The existing host order: the forward row grid with `eps`; or, backward, nothing
for no rows, else the weight-gradient grid and then the input-gradient row grid. -/
def launches (forward weight input : ComputeKernel) (h : Call) (backward : Bool) (eps : Ext) :
    List KernelLaunch :=
  if backward then
    if h.rows = 0 then [] else [rows weight (Geometry.featureCount h), rows input h.rows]
  else [rows forward h.rows [⟨"eps", .real, [], fun _ => eps⟩]]

namespace IO.FP
/-- The input, weight, saved-rstd and gradient arrays and the forward or backward outputs,
with the existing active-input mask (as in the earlier native IO). -/
def io (h : Call) (backward : Bool) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := Ports.inputs h
      outputs := Ports.outputs h backward
      buffers := ["x","w","r","dx","dw","y"]
      read := fun i => Fin.cases (fun _ j => j.1.val)
        (Fin.cases (fun _ j => j.1.val) (Fin.cases (fun _ j => j.1.val)
          (Fin.cases (fun _ j => j.1.val) (Fin.cases (fun _ j => j.1.val) (fun i => Fin.elim0 i))))) i
      inputMask := fun i _ _ => Ports.active h backward ⟨i.val, by simpa [Ports.inputs] using i.isLt⟩
      write := by
        cases backward <;> exact fun o => Fin.cases (fun _ j => j.1.val)
          (Fin.cases (fun _ j => j.1.val) (fun i => Fin.elim0 i)) o
      outputMask := fun _ _ _ => True
      scratch := []
      scratchWrite := fun i => Fin.elim0 i
      scratchMask := fun i => Fin.elim0 i }

/-- The existing condition: in a backward call with no rows, the weight-gradient input is
zero. -/
def admissible (h : Call) (backward : Bool) (xs : (io h backward).Inputs) : Prop :=
  backward = Bool.true → h.rows = 0 →
    ∀ j : Fin h.cols, xs ⟨4, by show 4 < 5; decide⟩ (j, ⟨⟩) = .fin 0
end IO.FP

section
variable (h : Call) (backward : Bool) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h backward) (IO.FP.admissible h backward) where
  launches := fun _ => launches (Kernels.forwardRuntime h) (Kernels.weightBackward h 256) (Kernels.backward h)
    h backward eps
  outputPrecision := ((IO.FP.io h backward).outputs.map (·.dtype))

/-- The candidate commutes the row-index product in the forward and input-gradient kernels. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h backward) (IO.FP.admissible h backward) where
  launches := fun _ => launches (Kernels.forwardRuntimeIndexCommuted h) (Kernels.weightBackward h 256)
    (Kernels.backwardIndexCommuted h) h backward eps
  outputPrecision := ((IO.FP.io h backward).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h backward eps ≡[R] candidate h backward eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h backward eps R

end

end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
