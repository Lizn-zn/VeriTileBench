import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rope_transform.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for the RoPE forward kernel and its
index-CSE candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RopeTransform.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every row program, with fresh registers and the grid size. -/
def jobs (r : Request) : List (Invocation Ext) :=
  (List.range r.rows).map (PublicIO.invocation Exact.back r)

namespace IO.FP
/-- The Q and K rows (updated in place) and the cosine and sine tables. -/
def io (r : Request) : ProgramIO Ext Ext :=
  windows (PublicIO.sourceIO Exact.back id id r)

/-- No condition: the old theorem holds for every request. -/
def admissible (r : Request) (_xs : (io r).Inputs) : Prop :=
  True
end IO.FP

section
variable (r : Request)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io r) (IO.FP.admissible r) where
  launches := fun _ => [.ofInvocations (kernel r) (jobs r)]
  outputPrecision := ((IO.FP.io r).outputs.map (·.dtype))

/-- The candidate shares common index subexpressions. -/
def candidate : RoundedKernelPair.Program (IO.FP.io r) (IO.FP.admissible r) where
  launches := fun _ => [.ofInvocations (IndexCSE.candidate r.parameters) (jobs r)]
  outputPrecision := ((IO.FP.io r).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original r ≡[R] candidate r

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem r R

end

end
end VeriTile.Bench.Repairs.RopeTransform.RoundedFP
