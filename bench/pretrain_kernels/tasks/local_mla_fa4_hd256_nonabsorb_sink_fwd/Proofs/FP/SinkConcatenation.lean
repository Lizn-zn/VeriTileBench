import bench.pretrain_kernels.tasks.local_mla_fa4_hd256_nonabsorb_sink_fwd.Proofs.FP.StageSources
import bench.support.FP.PointwiseScratch
import bench.support.FP.DenseRoundtrip

namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_hd256_nonabsorb_sink_fwd.SinkConcatenation

open VeriTile Triton FP FP.Structural

noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 11000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1900
attribute [local irreducible] TileShape.allIndices List.finRange

def originalCode (count : Nat) : ComputeKernel :=
  let vadd_6_ptr : RegionName := "vadd_6"
  let vto_copy_14_ptr : RegionName := "vto_copy_14"
  let vcat_4_ptr : RegionName := "vcat_4"
  triton {
    r59_z = tl.arange($(count))
    r59_value = tl.where((r59_z % $(129)) < $(128), tl.load($(vadd_6_ptr) + ((((r59_z / $(132096)) % $(2)) * $(131072)) + (((r59_z / $(16512)) % $(8)) * $(16384)) + (((r59_z / $(129)) % $(128)) * $(128)) + (((r59_z % $(129)) - $(0)) % $(128))), dtype=tl.bfloat16), tl.load($(vto_copy_14_ptr) + ((r59_z / $(16512)) % $(8)), dtype=tl.bfloat16))
    r59_value = r59_value.to(tl.bfloat16)
    r59_value = tl.broadcast_to(r59_value, [$(count)])
    tl.store($(vcat_4_ptr) + r59_z, r59_value)
  }

theorem original_source :
    (originalCode 264192).surfaceBody = StageSources.originalStages[59]! := rfl

def runOriginal {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α) :
    {t : State α // run M (originalCode count).surfaceBody s = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalCode, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
    Broadcast.rightIndex, TileShape.dropInsertedIndex, Option.bind, State.scatter_regs,
    integralMod, integralFloorDiv, TileShape.axisDim, ofFloat, toFloat, numericLt, natLt]
  rfl

theorem safeOriginal {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (bounds : RegionName → Nat) (scores : 262144 ≤ bounds "vadd_6")
    (sinks : 8 ≤ bounds "vto_copy_14") (result : count ≤ bounds "vcat_4") :
    Safety.traceSafeList M bounds (originalCode count).surfaceBody s := by
  simp [originalCode, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
    Broadcast.rightIndex, TileShape.dropInsertedIndex, Option.bind, State.scatter_regs,
    integralMod, integralFloorDiv, TileShape.axisDim, ofFloat, toFloat, numericLt, natLt,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive]
  repeat' constructor
  all_goals
    intro i
    have inside := i.isLt
    first
    | exact inside.trans_le result
    | exact Nat.lt_of_lt_of_le (by omega) scores
    | exact Nat.lt_of_lt_of_le (by omega) sinks

theorem original_at {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (i : Nat) (inside : i < count)
    (sameCast : ∀ p (x : α), M.cast p .bf16 .bf16 x = x)
    : (runOriginal M count s).val.mem "vcat_4" i =
      Cell.mk .bf16 (if i % 129 < 128 then (s.mem "vadd_6" (((i / 132096) % 2) * 131072 + ((i / 16512) % 8) * 16384 + ((i / 129) % 128) * 128 + (i % 129) % 128)).read .bf16
        else (s.mem "vto_copy_14" (i / 16512 % 8)).read .bf16) := by
  simp only [runOriginal]
  rw [PointwiseScratch.dense_at count "vcat_4" _ _ _ inside]
  try dsimp only
  simp only [sameCast, Nat.sub_zero, decide_eq_true_eq]
  try rfl

theorem frameOriginal {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (r : RegionName) (i : Nat) (outside : r ≠ "vcat_4" ∨ count ≤ i) :
    (runOriginal M count s).val.mem r i = s.mem r i := by
  simp only [runOriginal]
  exact DenseRoundtrip.dense_frame count "vcat_4" _ _ r i outside

#axiomsClean frameOriginal
#axiomsClean original_source
#axiomsClean safeOriginal
#axiomsClean original_at

def candidateFirstCode (count : Nat) : ComputeKernel :=
  let candidate_vmasked_fill_2_ptr : RegionName := "candidate_vmasked_fill_2"
  let candidate_vto_copy_24_ptr : RegionName := "candidate_vto_copy_24"
  let candidate_vcat_4_ptr : RegionName := "candidate_vcat_4"
  triton {
    r64_z = tl.arange($(count))
    r64_value = tl.where((r64_z % $(129)) < $(128), tl.load($(candidate_vmasked_fill_2_ptr) + ((((r64_z / $(16512)) % $(8)) * $(16384)) + (((r64_z / $(129)) % $(128)) * $(128)) + (((r64_z % $(129)) - $(0)) % $(128))), dtype=tl.float32), tl.load($(candidate_vto_copy_24_ptr) + ((r64_z / $(16512)) % $(8)), dtype=tl.float32))
    r64_value = r64_value.to(tl.float32)
    r64_value = tl.broadcast_to(r64_value, [$(count)])
    tl.store($(candidate_vcat_4_ptr) + r64_z, r64_value)
  }

theorem candidateFirst_source :
    (candidateFirstCode 132096).surfaceBody = StageSources.candidateStages[64]! := rfl

def runCandidateFirst {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α) :
    {t : State α // run M (candidateFirstCode count).surfaceBody s = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateFirstCode, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
    Broadcast.rightIndex, TileShape.dropInsertedIndex, Option.bind, State.scatter_regs,
    integralMod, integralFloorDiv, TileShape.axisDim, ofFloat, toFloat, numericLt, natLt]
  rfl

theorem safeCandidateFirst {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (bounds : RegionName → Nat) (scores : 131072 ≤ bounds "candidate_vmasked_fill_2")
    (sinks : 8 ≤ bounds "candidate_vto_copy_24") (result : count ≤ bounds "candidate_vcat_4") :
    Safety.traceSafeList M bounds (candidateFirstCode count).surfaceBody s := by
  simp [candidateFirstCode, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
    Broadcast.rightIndex, TileShape.dropInsertedIndex, Option.bind, State.scatter_regs,
    integralMod, integralFloorDiv, TileShape.axisDim, ofFloat, toFloat, numericLt, natLt,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive]
  repeat' constructor
  all_goals
    intro i
    have inside := i.isLt
    first
    | exact inside.trans_le result
    | exact Nat.lt_of_lt_of_le (by omega) scores
    | exact Nat.lt_of_lt_of_le (by omega) sinks

theorem candidateFirst_at {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (i : Nat) (inside : i < count)
    (sameCast : ∀ p (x : α), M.cast p .real .real x = x)
    (load32 : ∀ x : α, M.fp32Load x = x)
    : (runCandidateFirst M count s).val.mem "candidate_vcat_4" i =
      Cell.mk .real (if i % 129 < 128 then (s.mem "candidate_vmasked_fill_2" (((i / 16512) % 8) * 16384 + ((i / 129) % 128) * 128 + (i % 129) % 128)).read .real
        else (s.mem "candidate_vto_copy_24" (i / 16512 % 8)).read .real) := by
  simp only [runCandidateFirst]
  rw [PointwiseScratch.dense_at count "candidate_vcat_4" _ _ _ inside]
  try dsimp only
  simp only [sameCast, load32, Nat.sub_zero, decide_eq_true_eq]
  try rfl

theorem frameCandidateFirst {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (r : RegionName) (i : Nat) (outside : r ≠ "candidate_vcat_4" ∨ count ≤ i) :
    (runCandidateFirst M count s).val.mem r i = s.mem r i := by
  simp only [runCandidateFirst]
  exact DenseRoundtrip.dense_frame count "candidate_vcat_4" _ _ r i outside

#axiomsClean frameCandidateFirst
#axiomsClean candidateFirst_source
#axiomsClean safeCandidateFirst
#axiomsClean candidateFirst_at

def candidateSecondCode (count : Nat) : ComputeKernel :=
  let candidate_vmasked_fill_3_ptr : RegionName := "candidate_vmasked_fill_3"
  let candidate_vto_copy_28_ptr : RegionName := "candidate_vto_copy_28"
  let candidate_vcat_5_ptr : RegionName := "candidate_vcat_5"
  triton {
    r77_z = tl.arange($(count))
    r77_value = tl.where((r77_z % $(129)) < $(128), tl.load($(candidate_vmasked_fill_3_ptr) + ((((r77_z / $(16512)) % $(8)) * $(16384)) + (((r77_z / $(129)) % $(128)) * $(128)) + (((r77_z % $(129)) - $(0)) % $(128))), dtype=tl.float32), tl.load($(candidate_vto_copy_28_ptr) + ((r77_z / $(16512)) % $(8)), dtype=tl.float32))
    r77_value = r77_value.to(tl.float32)
    r77_value = tl.broadcast_to(r77_value, [$(count)])
    tl.store($(candidate_vcat_5_ptr) + r77_z, r77_value)
  }

theorem candidateSecond_source :
    (candidateSecondCode 132096).surfaceBody = StageSources.candidateStages[77]! := rfl

def runCandidateSecond {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α) :
    {t : State α // run M (candidateSecondCode count).surfaceBody s = some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateSecondCode, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
    Broadcast.rightIndex, TileShape.dropInsertedIndex, Option.bind, State.scatter_regs,
    integralMod, integralFloorDiv, TileShape.axisDim, ofFloat, toFloat, numericLt, natLt]
  rfl

theorem safeCandidateSecond {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (bounds : RegionName → Nat) (scores : 131072 ≤ bounds "candidate_vmasked_fill_3")
    (sinks : 8 ≤ bounds "candidate_vto_copy_28") (result : count ≤ bounds "candidate_vcat_5") :
    Safety.traceSafeList M bounds (candidateSecondCode count).surfaceBody s := by
  simp [candidateSecondCode, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
    Broadcast.rightIndex, TileShape.dropInsertedIndex, Option.bind, State.scatter_regs,
    integralMod, integralFloorDiv, TileShape.axisDim, ofFloat, toFloat, numericLt, natLt,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive]
  repeat' constructor
  all_goals
    intro i
    have inside := i.isLt
    first
    | exact inside.trans_le result
    | exact Nat.lt_of_lt_of_le (by omega) scores
    | exact Nat.lt_of_lt_of_le (by omega) sinks

theorem candidateSecond_at {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (i : Nat) (inside : i < count)
    (sameCast : ∀ p (x : α), M.cast p .real .real x = x)
    (load32 : ∀ x : α, M.fp32Load x = x)
    : (runCandidateSecond M count s).val.mem "candidate_vcat_5" i =
      Cell.mk .real (if i % 129 < 128 then (s.mem "candidate_vmasked_fill_3" (((i / 16512) % 8) * 16384 + ((i / 129) % 128) * 128 + (i % 129) % 128)).read .real
        else (s.mem "candidate_vto_copy_28" (i / 16512 % 8)).read .real) := by
  simp only [runCandidateSecond]
  rw [PointwiseScratch.dense_at count "candidate_vcat_5" _ _ _ inside]
  try dsimp only
  simp only [sameCast, load32, Nat.sub_zero, decide_eq_true_eq]
  try rfl

theorem frameCandidateSecond {α : Type} [Inhabited α] (M : Algebra α) (count : Nat) (s : State α)
    (r : RegionName) (i : Nat) (outside : r ≠ "candidate_vcat_5" ∨ count ≤ i) :
    (runCandidateSecond M count s).val.mem r i = s.mem r i := by
  simp only [runCandidateSecond]
  exact DenseRoundtrip.dense_frame count "candidate_vcat_5" _ _ r i outside

#axiomsClean frameCandidateSecond
#axiomsClean candidateSecond_source
#axiomsClean safeCandidateSecond
#axiomsClean candidateSecond_at

end
end VeriTile.Bench.PretrainKernels.local_mla_fa4_hd256_nonabsorb_sink_fwd.SinkConcatenation
