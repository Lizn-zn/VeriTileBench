import bench.support.FP.Lemmas.RotaryPair.Safety
/-! The RoPE execution, output and safety lemmas for an arbitrary carrier.
The proofs are those of `Execution`, `Output` and `Safety`; nothing in them
depends on the carrier. -/
namespace VeriTile.Triton.FP.RotaryPair.Generic
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Variant source referenceBody widenedBody shiftedBody
  interleavedBody partialBody bfAngleBody offset matrix_bound channel rotateFirst rotationPeer
  rotationHalf activeWidth direction denominator rotation_peer_bound)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 16000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1500
variable {α : Type} [Inhabited α]

def execution (M : Algebra α) (v : Variant) (rows sequence : Nat) (s : State α) :
    {t : State α // run M (source v rows sequence).surfaceBody s = some t} := by
  cases v
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, referenceBody, widenedBody, shiftedBody, interleavedBody, partialBody, bfAngleBody,
      ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg,
      numericEq, numericLt, natLt, integralMod, integralFloorDiv, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
    rfl


def frequency (M : Algebra α) (v : Variant) (j : Nat) : α :=
  let p := some ComputeDType.fp64
  let exponent := M.binary p .real .div
    (M.binary p .real .mul (M.literal p .real (-2.0))
      (M.cast p .real .real (M.fromNat (some .fp32) (channel v j))))
    (M.literal p .real (denominator v))
  M.cast (some .fp32) .real .real (M.binary p .real .pow (M.literal p .real 10000.0) exponent)

def phase (M : Algebra α) (v : Variant) (sequence r j : Nat) : α :=
  let p := some ComputeDType.fp32
  let position := M.cast p .real .real (M.fromNat p (r % sequence + direction v))
  let angle := M.binary p .real .mul position (frequency M v j)
  match v with
  | .bfAngle => M.cast p .bf16 .real (M.cast p .real .bf16 angle)
  | _ => M.cast p .real .real (M.cast p .real .real angle)

def inputAt (s : State α) (r j : Nat) : α :=
  (s.mem "q" (r*128+j)).read .bf16

def scalarResult (M : Algebra α) (v : Variant) (sequence : Nat) (s : State α)
    (r j : Nat) : α :=
  let p := some ComputeDType.fp32
  let theta := phase M v sequence r j
  let cos := M.unary p .cos theta
  let sin := M.unary p .sin theta
  let x := inputAt s r j
  let z := inputAt s r (rotationPeer v j)
  if j < activeWidth v then
    if rotationHalf v then
      let x := M.cast none .bf16 .bf16 x
      let z := M.cast none .bf16 .bf16 z
      let z := if rotateFirst v j then M.unary none (.neg .bf16) z else z
      M.cast none .bf16 .bf16
        (M.binary none .bf16 .add
          (M.binary none .bf16 .mul x (M.cast none .real .bf16 cos))
          (M.binary none .bf16 .mul z (M.cast none .real .bf16 sin)))
    else
      let x := M.cast p .bf16 .real x
      let z := M.cast p .bf16 .real z
      let z := if rotateFirst v j then M.unary p (.neg .real) z else z
      M.cast none .real .bf16
        (M.binary p .real .add
          (M.binary p .real .mul x (M.cast p .real .real cos))
          (M.binary p .real .mul z (M.cast p .real .real sin)))
  else x

theorem execution_mem (M : Algebra α) (v : Variant) (rows sequence : Nat) (s : State α) :
    (execution M v rows sequence s).val.mem =
      ((TileShape.allIndices [rows,128]).foldl
        (fun t i => t.write "out" (offset i) (Cell.mk .bf16
          (scalarResult M v sequence s i.1.val i.2.1.val))) s).mem := by
  have fullWidth (j : Fin 128) : j.val < 128 := j.isLt
  cases v <;> simp only [execution]
  all_goals rw [FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory]
  all_goals
    simp only [offset, scalarResult, rotationPeer, rotationHalf, rotateFirst, activeWidth, phase,
      channel, direction, denominator, frequency, inputAt, bop, ofFloat, toFloat, integralMod,
      integralFloorDiv, Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply,
      Nat.add_zero, Bool.false_eq_true, decide_eq_true_eq, fullWidth, if_true, ↓reduceIte, id_eq]

theorem output_cell (M : Algebra α) (v : Variant) (rows sequence : Nat) (s : State α)
    (i : TileIndex [rows,128]) :
    (execution M v rows sequence s).val.mem "out" (offset i) =
      Cell.mk .bf16 (scalarResult M v sequence s i.1.val i.2.1.val) := by
  rw [execution_mem]
  apply State.scatter_readback
  have equal : @offset rows = TileShape.linearIndex [rows,128] := by
    funext j
    simp [offset, TileShape.linearIndex, TileShape.product]
  rw [equal]
  exact FP.DenseTile.linearIndex_injective [rows,128]


theorem safe (M : Algebra α) (v : Variant) (rows sequence : Nat)
    (b : RegionName → Nat) (q : rows*128 ≤ b "q") (y : rows*128 ≤ b "out") (s : State α) :
    Safety.traceSafeList M b (source v rows sequence).surfaceBody s := by
  have reading (r : Fin rows) (j : Fin 128) : r.val*128+j.val < b "q" :=
    Nat.lt_of_lt_of_le (matrix_bound r j) q
  have peer (r : Fin rows) (j : Fin 128) : r.val*128+rotationPeer v j.val < b "q" :=
    reading r ⟨rotationPeer v j.val,rotation_peer_bound v j⟩
  have writing (r : Fin rows) (j : Fin 128) : r.val*128+j.val < b "out" :=
    Nat.lt_of_lt_of_le (matrix_bound r j) y
  cases v <;> simp [source, referenceBody, widenedBody, shiftedBody, interleavedBody, partialBody,
    bfAngleBody, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr,
    Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask, Safety.addressSafe,
    Safety.maskActive, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric, bop,
    numericEq, numericLt, natLt, integralMod, integralFloorDiv, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, TileShape.dropInsertedIndex]
  all_goals simp only [Safety.safeOp.eq_def, true_and, and_true]
  all_goals exact ⟨reading,fun r j => peer r j,reading,writing⟩


end
end VeriTile.Triton.FP.RotaryPair.Generic
