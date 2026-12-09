import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.layer_norm_fwd.Proofs.GridPair

/-! Public rounded-real FP equivalence for the complete layer-norm forward row grid and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwd
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One program per row on axis 0. -/
def launch (k : ComputeKernel) (M : Nat) : KernelLaunch :=
  ⟨k, (List.finRange M).map fun row =>
    { pids := fun ax => if ax = 0 then row.val else 0,
      numPids := some fun ax => if ax = 0 then M else 1 }⟩

namespace IO.FP
/-- The nine input ports and seven output ports at their strided addresses, with the
optional ports' masks (as in the earlier native IO). -/
def io (f : Flags) (r : Regions) (stride : Strides) (M N : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := NativeInterface.inputPorts r M N
      outputs := NativeInterface.outputPorts r M N
      scratch := []
      buffers := [r.x,r.x1,r.residual,r.weight,r.bias,r.weight1,r.bias1,r.rowscale,r.seeds,
        r.y,r.y1,r.mean,r.rstd,r.residualOut,r.dropoutMask]
      read := fun port _ j =>
        RealInterface.inputAddress stride N port (NativeInterface.inputIndex r M N port j)
      inputMask := fun port _ j =>
        RealInterface.inputActive f M port (NativeInterface.inputIndex r M N port j)
      write := fun port _ j =>
        RealInterface.outputAddress stride M N port (NativeInterface.outputIndex r M N port j)
      outputMask := fun port _ _ => RealInterface.outputActive f port
      scratchWrite := fun port => Fin.elim0 port
      scratchMask := fun port => Fin.elim0 port }

/-- The existing conditions: a supported width, read regions separate from written
regions, and the native geometry. -/
def admissible (f : Flags) (r : Regions) (stride : Strides) (M N : Nat) (_xs : (io f r stride M N).Inputs) : Prop :=
  widthCheck N = Bool.true ∧ Domain.ReadWriteSeparated f r ∧
    NativeGeometry.Geometry f r stride M N
end IO.FP

section
variable (f : Flags) (r : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io f r stride M N) (IO.FP.admissible f r stride M N) where
  launches := fun _ => [launch (quoted f r stride M N eps p) M]
  outputPrecision := ((IO.FP.io f r stride M N).outputs.map (·.dtype))

/-- The candidate commutes X's initial row/stride product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io f r stride M N) (IO.FP.admissible f r stride M N) where
  launches := fun _ => [launch (Pair.indexCommuted f r stride M N eps p).kernel M]
  outputPrecision := ((IO.FP.io f r stride M N).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original f r stride M N eps p ≡[R] candidate f r stride M N eps p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem f r stride M N eps p R

end

end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
