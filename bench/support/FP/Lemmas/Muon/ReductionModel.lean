import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.Lemmas.Muon.ReductionModel

open VeriTile Triton FP.Structural

noncomputable section

/-- Use the same ordered addition over the selected axis in both source
programs. The primitive addition, square root and other operations are
supplied by the common model. -/
def ordered {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (d : FloatDType) (n : Nat) (atLane : Fin n → α) : α :=
  (List.finRange n).foldl (fun acc j => M.binary p d .add acc (atLane j)) (M.literal p d 0)

private def axisInputs {α : Type} {d : FloatDType} (shape : TileShape)
    (axis : Fin shape.length) (keepDims : Bool) (xs : Values α d.toTileDType shape)
    (i : TileIndex (TileShape.reduceShape shape axis keepDims)) :
    Fin (TileShape.axisDim shape axis) → α :=
  match keepDims with
  | false => fun j => toFloat d (xs (TileShape.insertAxisIndex shape axis i j))
  | true => fun j => toFloat d (xs (TileShape.replaceAxisIndex shape axis i j))

def model {α : Type} (M : Algebra α) : Algebra α :=
  { M with
    reduceSum := fun p {shape} axis keepDims xs i =>
      ordered M p .real (TileShape.axisDim shape axis) (axisInputs (d := .real) shape axis keepDims xs i)
    reduceSumTyped := fun p d {shape} axis keepDims xs =>
      some (fun i => ofFloat d
        (ordered M p d (TileShape.axisDim shape axis) (axisInputs (d := d) shape axis keepDims xs i))) }

theorem row_sum {α : Type} (M : Algebra α) (p : Option ComputeDType)
    (d : FloatDType) (rows lanes : Nat) (xs : Values α d.toTileDType [rows, lanes]) :
    (model M).reduceSumTyped p d (shape := [rows, lanes]) 1 false xs =
      some (fun i =>
        ofFloat d (ordered M p d lanes (fun j => toFloat d (xs (i.1, j, PUnit.unit))))) := rfl

#axiomsClean row_sum

end
end VeriTile.Bench.Lemmas.Muon.ReductionModel
