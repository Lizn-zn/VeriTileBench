import bench.support.FP.Lemmas.StableTopK.ScratchSource
import bench.support.FP.PointwiseScratch
import VeriTile.Triton.Float.StructuralSafetyLoops

namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

/-- Total comparison callbacks for the common BF16 primitive interpreter.
The proof uses the same comparisons on the same cells on both sides. -/
def model {α : Type} (rest : Algebra α) (eq lt : α→α→Bool) : Algebra α :=
  {rest with
    compareEq := fun p d=>if d=.bf16 then some eq else rest.compareEq p d
    compareLt := fun p d=>if d=.bf16 then some lt else rest.compareLt p d}

theorem comparison_eq {α : Type} (rest : Algebra α) (eq lt : α→α→Bool)
    (p : Option ComputeDType) : (model rest eq lt).compareEq p .bf16 = some eq := rfl

theorem comparison_lt {α : Type} (rest : Algebra α) (eq lt : α→α→Bool)
    (p : Option ComputeDType) : (model rest eq lt).compareLt p .bf16 = some lt := rfl

abbrev Agree {α : Type} (n : Nat) (a b : State α) (left right : RegionName) :=
  ∀ (i : Fin n), a.mem left i.val=b.mem right i.val

abbrev readIndex (rowWidth rowCount z lane : Nat) :=
  ((z / rowWidth) % rowCount)*rowWidth+lane%rowWidth

theorem address_bound (z i : Nat) : readIndex 4096 256 z i<1048576 := by
  have h1 := Nat.mod_lt (z/4096) (by decide : 0<256)
  have h2 := Nat.mod_lt i (by decide : 0<4096)
  unfold readIndex
  omega


end
end VeriTile.Triton.FP.StableTopKScratch
