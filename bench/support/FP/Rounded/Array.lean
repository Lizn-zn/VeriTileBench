import bench.support.FP.Rounded.Algorithm
import VeriTile.Triton.Float.ArrayProgramIO

/-! The public IO of a rounded-real pair from the arrays of an existing
`ArrayProgramIO` whose read footprint does not depend on the input values.
Input array `i` with footprint `reads i` becomes one channel of shape
`[(reads i).length]`: its element `j` is the array element at the `j`-th
listed offset. Array elements outside the footprint are not inputs, since no
program reads them. Two arrays on the same buffer (aliased views) stay two
channels on that buffer. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural
noncomputable section

namespace ArrayIO
variable (inputs : List ArrayIOChannel) (reads : Fin inputs.length → List Nat)

/-- Array `i` restricted to its footprint. -/
def input (i : Fin inputs.length) : IOChannel :=
  ⟨inputs[i].dtype, [(reads i).length], inputs[i].buf⟩

/-- The offset of a channel element in its array. -/
def offset (i : Fin (List.ofFn (input inputs reads)).length)
    (idx : TileIndex ((List.ofFn (input inputs reads))[i]).shape) : Nat :=
  let x : TileIndex [(reads (i.cast List.length_ofFn)).length] :=
    Eq.mp (by rw [Algorithm.get_ofFn]; rfl) idx
  (reads (i.cast List.length_ofFn))[x.1]

/-- Element `j` of the footprint of array `i`. -/
def get (xs : ChannelValues Ext (List.ofFn (input inputs reads))) (i : Fin inputs.length)
    (j : Fin (reads i).length) : Value Ext inputs[i].dtype :=
  let i' : Fin (List.ofFn (input inputs reads)).length := i.cast List.length_ofFn.symm
  Eq.mp (by rw [Algorithm.get_ofFn]; rfl)
    (xs i' (Eq.mpr (by rw [Algorithm.get_ofFn]; rfl) ((j, ⟨⟩) : TileIndex [(reads i).length])))

end ArrayIO

open ArrayIO in
/-- The footprints of `inputs` as input channels, and the given output windows. -/
def ofArray (inputs : List ArrayIOChannel) (reads : Fin inputs.length → List Nat)
    (outputs : List IOChannel) (buffers : List RegionName)
    (write : (o : Fin outputs.length) → TileIndex (outputs[o]).shape → Nat)
    (outputMask : (o : Fin outputs.length) → TileIndex (outputs[o]).shape → Prop :=
      fun _ _ => True) : ProgramIO Ext Ext where
  inputs := List.ofFn (input inputs reads)
  outputs := outputs
  scratch := []
  buffers := buffers
  read := fun i _ idx => offset inputs reads i idx
  inputMask := fun _ _ _ => True
  write := fun o _ => write o
  outputMask := fun o _ => outputMask o
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

end
end VeriTile.Bench.RoundedExt
