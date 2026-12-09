import bench.support.FP.Lemmas.RotaryPair.Model
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion

namespace VeriTile.Triton.FP.RotaryPair
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 13000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

def execution (M : Algebra Carrier) (v : Variant) (rows sequence : Nat) (s : State Carrier) :
    {t : State Carrier // run M (source v rows sequence).surfaceBody s = some t} := by
  cases v
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, referenceBody, widenedBody, shiftedBody, interleavedBody, partialBody, bfAngleBody,
      ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg,
      numericEq, numericLt, natLt, integralMod, integralFloorDiv, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl

def offset {rows : Nat} (i : TileIndex [rows,128]) : Nat :=
  i.1.val*128+i.2.1.val

theorem matrix_bound {rows : Nat} (r : Fin rows) (j : Fin 128) :
    r.val * 128 + j.val < rows * 128 := by
  have next := Nat.mul_le_mul_right 128 (Nat.succ_le_of_lt r.isLt)
  rw [Nat.succ_mul] at next
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left j.isLt _) next

#axiomsClean execution
#axiomsClean matrix_bound
end
end VeriTile.Triton.FP.RotaryPair
