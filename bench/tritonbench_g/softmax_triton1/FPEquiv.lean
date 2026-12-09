import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.softmax_triton1.Proofs.Rewrite

/-! Public rounded-real FP equivalence for one row program of the softmax kernel and its
reciprocal-multiply candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- Row `pid`'s FP32 input lanes and FP32 output lanes at the kernel's strided addresses;
lanes at or beyond `n` are inactive. -/
def io (out inp : RegionName) (ib ob ir ic orow oc n B pid : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := [⟨.fp32, [B], inp⟩]
      outputs := [⟨.fp32, [B], out⟩]
      scratch := []
      buffers := [inp, out]
      read := fun i => Fin.cases (fun _ j => ib + pid*ir + j.1.val*ic) (fun z => Fin.elim0 z) i
      inputMask := fun i => Fin.cases (fun _ j => j.1.val < n) (fun z => Fin.elim0 z) i
      write := fun o => Fin.cases (fun _ j => ob + pid*orow + j.1.val*oc) (fun z => Fin.elim0 z) o
      outputMask := fun o => Fin.cases (fun _ j => j.1.val < n) (fun z => Fin.elim0 z) o
      scratchWrite := fun k => Fin.elim0 k
      scratchMask := fun k => Fin.elim0 k }

/-- The existing launch condition: a positive block. -/
def admissible (out inp : RegionName) (ib ob ir ic orow oc n B pid : Nat) (_xs : (io out inp ib ob ir ic orow oc n B pid).Inputs) : Prop :=
  0 < B
end IO.FP

section
variable (out inp : RegionName) (ib ob ir ic orow oc n B pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io out inp ib ob ir ic orow oc n B pid) (IO.FP.admissible out inp ib ob ir ic orow oc n B pid) where
  launches := fun _ => [.at (softmax_kernel out inp ib ob ir ic orow oc n B) pid]
  outputPrecision := ((IO.FP.io out inp ib ob ir ic orow oc n B pid).outputs.map (·.dtype))

/-- The candidate multiplies by the reciprocal of the shared denominator. -/
def candidate : RoundedKernelPair.Program (IO.FP.io out inp ib ob ir ic orow oc n B pid) (IO.FP.admissible out inp ib ob ir ic orow oc n B pid) where
  launches := fun _ => [.at (reciprocal_kernel out inp ib ob ir ic orow oc n B) pid]
  outputPrecision := ((IO.FP.io out inp ib ob ir ic orow oc n B pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original out inp ib ob ir ic orow oc n B pid ≡[R] candidate out inp ib ob ir ic orow oc n B pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem out inp ib ob ir ic orow oc n B pid R

end

end
end VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP
