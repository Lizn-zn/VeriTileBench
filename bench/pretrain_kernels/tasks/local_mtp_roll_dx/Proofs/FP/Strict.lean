import bench.pretrain_kernels.tasks.local_mtp_roll_dx.Contract
import bench.support.FP.DenseRoundtrip
import bench.support.FP.SingleLaunch
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

namespace VeriTile.Bench.PretrainKernels.local_mtp_roll_dx.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace RollProof
open FP.DenseRoundtrip

def leftExecution {α : Type} [Inhabited α] (M : Algebra α) (s : State α) :
    {t : State α // FP.Structural.exec M Kernels.original s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [Kernels.original, ComputeKernel.surfaceBody, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

def rightExecution {α : Type} [Inhabited α] (M : Algebra α) (s : State α) :
    {t : State α // FP.Structural.exec M Kernels.candidate s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [Kernels.candidate, ComputeKernel.surfaceBody, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

alias linear_index := VeriTile.Bench.Lemmas.IndexBounds.mtp_roll_linear_index

def shifted (i : Fin 256) : Fin 256 :=
  ⟨(i.val / 128 % 2)*128 + (i.val % 128 + 127) % 128, by
    have := i.isLt
    omega⟩

theorem same_output {α : Type} [Inhabited α] (M : Algebra α) (s : State α) (i : Fin 256) :
    (leftExecution M s).val.mem "out" i.val = (rightExecution M s).val.mem "out" i.val := by
  simp only [leftExecution, rightExecution]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, linear_index i]
  rw [dense_read 256 "vslice_backward" _ _ i]
  simp only [Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod]
  have candidateOffset : (i.val / 128 % 2) * 128 + (i.val % 128 + 127) % 128 =
      (shifted i).val := rfl
  rw [candidateOffset, dense_read 256 "candidate_vselect_scatter_1" _ _ (shifted i)]
  simp only [Cell.read_same]
  have hi := i.isLt
  by_cases zero : i.val % 128 = 0
  · have last : (shifted i).val % 128 = 127 := by dsimp [shifted]; omega
    simp [bop, Broadcast.leftIndex, Broadcast.rightIndex, integralMod, integralFloorDiv, zero, last]
  · have notlast : (shifted i).val % 128 ≠ 127 := by dsimp [shifted]; omega
    have row : (shifted i).val / 128 % 2 = i.val / 128 % 2 := by dsimp [shifted]; omega
    have col : (shifted i).val % 128 = i.val % 128 - 1 := by dsimp [shifted]; omega
    have lower : 1 ≤ i.val % 128 := by omega
    have upper : i.val % 128 < 128 := by omega
    have inside : i.val % 128 - 1 < 128 := by omega
    simp [bop, Broadcast.leftIndex, Broadcast.rightIndex, integralMod, integralFloorDiv,
      lower, upper, Nat.ne_of_lt upper, notlast, row, col, Nat.mod_one, Nat.mod_eq_of_lt inside]

theorem left_frame {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (q : RegionName) (offset : Nat) (hs : q ≠ "vslice_backward" ∨ 256 ≤ offset)
    (hy : q ≠ "out" ∨ 256 ≤ offset) :
    (leftExecution M s).val.mem q offset = s.mem q offset := by
  simp only [leftExecution]
  rw [dense_frame 256 _ _ _ q offset hy, dense_frame 256 _ _ _ q offset hs]

theorem left_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hx : 256 ≤ bounds "input0") (hs : 256 ≤ bounds "vslice_backward") (hy : 256 ≤ bounds "out")
    (s : State α) : FP.Structural.Safety.traceSafeList M bounds Kernels.original.surfaceBody s := by
  simp [Kernels.original, ComputeKernel.surfaceBody, FP.Structural.Safety.traceSafeList, FP.Structural.Safety.stepSafe,
    FP.Structural.Safety.safeExpr, FP.Structural.Safety.safeCompute, FP.Structural.Safety.safeOp, FP.Structural.Safety.safeAddress, FP.Structural.Safety.safeMask,
    FP.Structural.Safety.addressSafe, FP.Structural.Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
  all_goals try simp only [FP.Structural.Safety.safeOp.eq_def]
  all_goals try simp [FP.Structural.Safety.safeAddress, FP.Structural.Safety.safeMask,
    FP.Structural.Safety.addressSafe, FP.Structural.Safety.maskActive, evalOp_unfold,
    State.setReg, numeric, numericEq, numericLe, natLt, natLe, bop, Region.cast, Option.bind,
    Broadcast.leftIndex, Broadcast.rightIndex, integralMod, integralFloorDiv, State.scatter_regs]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; refine Nat.lt_of_lt_of_le ?_ hx; have := i.isLt; omega)
    | (intro i; refine Nat.lt_of_lt_of_le ?_ hs; have := i.isLt; omega)
    | (intro i; exact i.isLt.trans_le hy)

theorem right_frame {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (q : RegionName) (offset : Nat) (hs : q ≠ "candidate_vselect_scatter_1" ∨ 256 ≤ offset)
    (hy : q ≠ "out" ∨ 256 ≤ offset) :
    (rightExecution M s).val.mem q offset = s.mem q offset := by
  simp only [rightExecution]
  rw [dense_frame 256 _ _ _ q offset hy, dense_frame 256 _ _ _ q offset hs]

private theorem candidate_offset_bound (i : Nat) : i / 128 % 2 * 128 + (i + 127) % 128 < 256 := by
  have row : i / 128 % 2 < 2 := Nat.mod_lt _ (by decide)
  have col : (i + 127) % 128 < 128 := Nat.mod_lt _ (by decide)
  omega

theorem right_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hx : 256 ≤ bounds "input0") (hs : 256 ≤ bounds "candidate_vselect_scatter_1") (hy : 256 ≤ bounds "out")
    (s : State α) : FP.Structural.Safety.traceSafeList M bounds Kernels.candidate.surfaceBody s := by
  simp [Kernels.candidate, ComputeKernel.surfaceBody, FP.Structural.Safety.traceSafeList, FP.Structural.Safety.stepSafe,
    FP.Structural.Safety.safeExpr, FP.Structural.Safety.safeCompute, FP.Structural.Safety.safeOp, FP.Structural.Safety.safeAddress, FP.Structural.Safety.safeMask,
    FP.Structural.Safety.addressSafe, FP.Structural.Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
  all_goals try simp only [FP.Structural.Safety.safeOp.eq_def]
  all_goals try simp [FP.Structural.Safety.safeAddress, FP.Structural.Safety.safeMask,
    FP.Structural.Safety.addressSafe, FP.Structural.Safety.maskActive, evalOp_unfold,
    State.setReg, numeric, numericEq, numericLe, natLt, natLe, bop, Region.cast, Option.bind,
    Broadcast.leftIndex, Broadcast.rightIndex, integralMod, integralFloorDiv, State.scatter_regs]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; refine Nat.lt_of_lt_of_le ?_ hx; have := i.isLt; omega)
    | (intro i; exact i.isLt.trans_le hs)
    | (intro i; exact (candidate_offset_bound i.val).trans_le hs)
    | (intro i; exact i.isLt.trans_le hy)
end RollProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  intro vals _ bounds bounded initial _
  change (IO.FP.io α).InBounds bounds vals at bounded
  have hx : 256 ≤ bounds "input0" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "input0" := bounded.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have ha : 256 ≤ bounds "vslice_backward" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "vslice_backward" := bounded.2.2.2 (0 : Fin 2) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hc : 256 ≤ bounds "candidate_vselect_scatter_1" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "candidate_vselect_scatter_1" := bounded.2.2.2 (1 : Fin 2) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 256 ≤ bounds "out" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "out" := bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation α := {kernel := Kernels.original, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  let left := RollProof.leftExecution M seed
  let right := RollProof.rightExecution M seed
  refine ⟨?_, ?_, left.val, right.val, ?_, ?_, ?_, ?_, ?_⟩
  · simp [single, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact RollProof.left_safe M bounds hx ha hy seed
  · simp [single, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact RollProof.right_safe M bounds hx hc hy seed
  · simpa [single, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run] using left.property
  · simpa [single, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run] using right.property
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.val.mem "out" (TileShape.linearIndex [256] j)) =
      mapCell id (right.val.mem "out" (TileShape.linearIndex [256] j))
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
      congrArg (mapCell id) (RollProof.same_output M seed j.1)
  · intro q offset outside
    change (IO.FP.io α).Outside vals q offset at outside
    have oY := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have oS := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "vslice_backward" offset fun i => by
      have h : q ≠ "vslice_backward" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (0 : Fin 2) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (RollProof.left_frame M seed q offset oS oY).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (IO.FP.io α).Outside vals q offset at outside
    have oY := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have oS := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "candidate_vselect_scatter_1" offset fun i => by
      have h : q ≠ "candidate_vselect_scatter_1" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (1 : Fin 2) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (RollProof.right_frame M seed q offset oS oY).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_mtp_roll_dx.Strict
