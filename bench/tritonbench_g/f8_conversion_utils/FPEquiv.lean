import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.f8_conversion_utils.IO
import bench.tritonbench_g.f8_conversion_utils.Proofs.SourceEquivalence

/-! Public rounded-real FP equivalence for one program of the FP8 conversion kernel and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The program's active input tile in the profile's input storage dtype and its output tile
in the output storage dtype (the earlier public IO's windows). -/
def io (p : Source.Profile) (Y X : RegionName) (N B pid : Nat) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := [⟨p.input.toTileDType,[B],X⟩]
      outputs := [⟨p.output.toTileDType,[B],Y⟩]
      scratch := []
      buffers := [X,Y]
      read := fun i => Fin.cases (fun _ j => pid*B+j.1.val) (fun z => Fin.elim0 z) i
      inputMask := fun i => Fin.cases (fun _ j => pid*B+j.1.val<N) (fun z => Fin.elim0 z) i
      write := fun o => Fin.cases (fun _ j => pid*B+j.1.val) (fun z => Fin.elim0 z) o
      outputMask := fun o => Fin.cases (fun _ j => pid*B+j.1.val<N) (fun z => Fin.elim0 z) o
      scratchWrite := fun k => Fin.elim0 k
      scratchMask := fun k => Fin.elim0 k }

/-- No condition on the inputs. -/
def admissible (p : Source.Profile) (Y X : RegionName) (N B pid : Nat) (_xs : (io p Y X N B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Source.Profile) (Y X : RegionName) (N B pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p Y X N B pid) (IO.FP.admissible p Y X N B pid) where
  launches := fun _ => [.at (Source.kernel p Y X N B) pid]
  outputPrecision := ((IO.FP.io p Y X N B pid).outputs.map (·.dtype))

/-- The candidate commutes the integer index multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p Y X N B pid) (IO.FP.admissible p Y X N B pid) where
  launches := fun _ => [.at (Source.indexCommuted p Y X N B) pid]
  outputPrecision := ((IO.FP.io p Y X N B pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p Y X N B pid ≡[R] candidate p Y X N B pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p Y X N B pid R

end

end
end VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP
