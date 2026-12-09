import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.rope_backward_transform.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for the complete RoPE backward grid and its
index-shared candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RopeBackwardTransform.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One launch over every row program in the existing launch list; programs inside a
launch run in any order. -/
def launches (k : ComputeKernel) (r : Request) : List KernelLaunch :=
  [⟨k, (KernelContract.launchRows r).map fun row =>
    { pids := fun ax => if ax = 0 then row else 0 }⟩]

namespace IO.FP
/-- Q, K and the independently strided cosine/sine tables; Q and K are updated in place and
every element of both is compared, including the unchanged odd tails (the earlier IO's
result window). -/
def io (r : Request) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := PublicIO.inputs r
      outputs := PublicIO.outputs r
      scratch := []
      buffers := ["Q","K","C","S"]
      read := fun port _ => match port with
        | ⟨0,_⟩ => fun j => r.offset Bool.false j.1.val j.2.1.val j.2.2.1.val
        | ⟨1,_⟩ => fun j => r.offset Bool.true j.1.val j.2.1.val j.2.2.1.val
        | ⟨2,_⟩ => fun j => j.1.val*r.cosRowStride+j.2.1.val*r.cosColStride
        | ⟨3,_⟩ => fun j => j.1.val*r.sinRowStride+j.2.1.val*r.sinColStride
        | ⟨k+4,h⟩ => False.elim (by simp [PublicIO.inputs] at h)
      inputMask := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ => fun _ => True
        | ⟨2,_⟩ | ⟨3,_⟩ => fun _ => KernelContract.launched r
        | ⟨k+4,h⟩ => False.elim (by simp [PublicIO.inputs] at h)
      write := fun port _ => match port with
        | ⟨0,_⟩ => fun j => r.offset Bool.false j.1.val j.2.1.val j.2.2.1.val
        | ⟨1,_⟩ => fun j => r.offset Bool.true j.1.val j.2.1.val j.2.2.1.val
        | ⟨k+2,h⟩ => False.elim (by simp [PublicIO.outputs] at h)
      outputMask := fun _ _ _ => True
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

/-- No condition on the inputs. -/
def admissible (r : Request) (_xs : (io r).Inputs) : Prop :=
  True
end IO.FP

section
variable (r : Request)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io r) (IO.FP.admissible r) where
  launches := fun _ => launches (Source.kernel .fp32 .fp32 (parameters r)) r
  outputPrecision := ((IO.FP.io r).outputs.map (·.dtype))

/-- The candidate shares a repeated index computation. -/
def candidate : RoundedKernelPair.Program (IO.FP.io r) (IO.FP.admissible r) where
  launches := fun _ => launches (IndexCSE.candidate (parameters r)) r
  outputPrecision := ((IO.FP.io r).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original r ≡[R] candidate r

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem r R

end

end
end VeriTile.Bench.Repairs.RopeBackwardTransform.RoundedFP
