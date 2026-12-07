import bench.support.FP.Lemmas.RegisterRenaming.PositionCorrespondence
namespace VeriTile.Triton.FP.Structural.RegisterRenaming

open VeriTile Triton FP.Structural

private theorem int_as_real (names : Renaming) {shape : TileShape}
    {x y : Op .int shape} (inside : OpCorrespondence names x y) :
    OpCorrespondence names (.intToReal x) (.intToReal y) := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, inside.safety]

/-- Extend positional correspondence through the signed index conversion. -/
macro "prove_signed_position_correspondence" : tactic => `(tactic|
  repeat' first
    | (solve | prove_position_correspondence)
    | apply ProgramCorrespondence.cons
    | apply assignment_between
    | apply store_between
    | apply precision_scope
    | apply addition
    | apply subtraction
    | apply multiplication
    | apply division
    | apply int_as_real)

#axiomsClean int_as_real

end VeriTile.Triton.FP.Structural.RegisterRenaming
