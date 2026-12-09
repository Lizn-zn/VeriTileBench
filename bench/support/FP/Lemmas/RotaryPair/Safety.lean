import bench.support.FP.Lemmas.RotaryPair.Output
namespace VeriTile.Triton.FP.RotaryPair
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 16000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1500

/-- Every source reads a partner from the same physical row. -/
theorem rotation_peer_bound (v : Variant) (j : Fin 128) :
    rotationPeer v j.val < 128 := by
  have bound := j.isLt
  cases v <;> simp only [rotationPeer] <;> split <;> omega

theorem safe (M : Algebra Carrier) (v : Variant) (rows sequence : Nat)
    (b : RegionName → Nat) (q : rows*128 ≤ b "q") (y : rows*128 ≤ b "out") (s : State Carrier) :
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

#axiomsClean rotation_peer_bound
#axiomsClean safe
end
end VeriTile.Triton.FP.RotaryPair
