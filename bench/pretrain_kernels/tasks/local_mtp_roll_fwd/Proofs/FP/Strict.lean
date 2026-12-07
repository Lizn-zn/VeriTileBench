import bench.pretrain_kernels.tasks.local_mtp_roll_fwd.Contract
import bench.support.FP.DenseRoundtrip
import bench.support.FP.SingleLaunch
import bench.bug_detection.RoundedStrictBridge
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

namespace VeriTile.Bench.PretrainKernels.local_mtp_roll_fwd.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false
open FP.Structural
open VeriTile.Bench
open scoped VeriTile.Spec

namespace RollProof
open VeriTile.Bench.RoundedExt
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

def ZeroPreserved (M : Algebra Ext) : Prop :=
  (∀ p d, M.literal p d 0 = .fin 0) ∧
  (∀ p src dst, M.cast p src dst (.fin 0) = .fin 0)

theorem rounded_zero (r : Rounding) (plans : Plans) :
    ZeroPreserved (RoundedKernelPair.backend r plans) := by
  constructor
  · intro p d
    exact r.round_none_zero p d
  · intro p src dst
    exact r.round_none_zero p dst

theorem same_output (M : Algebra Ext) (zero : ZeroPreserved M) (s : State Ext) (i : Fin 256) :
    (leftExecution M s).val.mem "out" i.val = (rightExecution M s).val.mem "out" i.val := by
  simp only [leftExecution, rightExecution]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, linear_index i]
  rw [dense_read 256 "vcat" _ _ i]
  simp only [Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, linear_index i]
  rw [dense_read 256 "candidate_vselect_scatter" _ _ i]
  simp only [Cell.read_same]
  have hi := i.isLt
  have row : i.val / 128 % 2 < 2 := Nat.mod_lt _ (by decide)
  by_cases last : i.val % 128 = 127
  · simp [bop, Broadcast.leftIndex, Broadcast.rightIndex, integralMod, integralFloorDiv, last]
    rw [dense_read 2 "candidate_vfill" _ _ ⟨i.val / 128 % 2,row⟩]
    simp only [Cell.read_same]
    have h0 : M.literal none .real (0.0 : ℝ) = .fin 0 := by
      convert zero.1 none .real using 1 <;> norm_num
    simp only [h0, zero.2]
  · have inside : i.val % 128 < 127 := by omega
    simp [bop, Broadcast.leftIndex, Broadcast.rightIndex, integralMod, integralFloorDiv, last, inside]
    rw [dense_frame 2 "candidate_vfill" _ _ "input0" _ (Or.inl (by decide))]
theorem left_frame {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (q : RegionName) (offset : Nat) (hs : q ≠ "vcat" ∨ 256 ≤ offset)
    (hy : q ≠ "out" ∨ 256 ≤ offset) :
    (leftExecution M s).val.mem q offset = s.mem q offset := by
  simp only [leftExecution]
  rw [dense_frame 256 _ _ _ q offset hy, dense_frame 256 _ _ _ q offset hs]

theorem left_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hx : 256 ≤ bounds "input0") (hs : 256 ≤ bounds "vcat") (hy : 256 ≤ bounds "out")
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
    (q : RegionName) (offset : Nat) (hz : q ≠ "candidate_vfill" ∨ 2 ≤ offset)
    (hs : q ≠ "candidate_vselect_scatter" ∨ 256 ≤ offset)
    (hy : q ≠ "out" ∨ 256 ≤ offset) :
    (rightExecution M s).val.mem q offset = s.mem q offset := by
  simp only [rightExecution]
  rw [dense_frame 256 _ _ _ q offset hy, dense_frame 256 _ _ _ q offset hs,
    dense_frame 2 _ _ _ q offset hz]

theorem right_safe {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName → Nat)
    (hx : 256 ≤ bounds "input0") (hz : 2 ≤ bounds "candidate_vfill")
    (hs : 256 ≤ bounds "candidate_vselect_scatter") (hy : 256 ≤ bounds "out")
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
    | exact Nat.lt_of_lt_of_le (by decide : 0 < 2) hz
    | exact Nat.lt_of_lt_of_le (by decide : 1 < 2) hz
    | (intro i; refine Nat.lt_of_lt_of_le ?_ hx; have := i.isLt; omega)
    | (intro i; refine Nat.lt_of_lt_of_le ?_ hz; have := i.isLt; omega)
    | (intro i; refine Nat.lt_of_lt_of_le ?_ hs; have := i.isLt; omega)
    | (intro i; exact i.isLt.trans_le hy)
end RollProof
/-- Zero-preserving backends give identical output and exterior frames. -/
theorem agree (M : Algebra RoundedExt.Ext) (zero : RollProof.ZeroPreserved M)
    (Allowed : (IO.FP.io RoundedExt.Ext).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io RoundedExt.Ext) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io RoundedExt.Ext) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  intro vals _ bounds bounded initial _
  change (IO.FP.io RoundedExt.Ext).InBounds bounds vals at bounded
  have hx : 256 ≤ bounds "input0" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "input0" := bounded.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have ha : 256 ≤ bounds "vcat" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "vcat" := bounded.2.2.2 (0 : Fin 3) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hz : 2 ≤ bounds "candidate_vfill" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [2] (i,PUnit.unit) < bounds "candidate_vfill" := bounded.2.2.2 (1 : Fin 3) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hc : 256 ≤ bounds "candidate_vselect_scatter" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "candidate_vselect_scatter" := bounded.2.2.2 (2 : Fin 3) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 256 ≤ bounds "out" := FP.DenseRoundtrip.bound_of_lanes fun i => by
    have h : TileShape.linearIndex [256] (i,PUnit.unit) < bounds "out" := bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let job : Invocation RoundedExt.Ext := {kernel := Kernels.original, backend := M, pids := fun _ => 0}
  let seed := job.initial initial
  let left := RollProof.leftExecution M seed
  let right := RollProof.rightExecution M seed
  refine ⟨?_, ?_, left.val, right.val, ?_, ?_, ?_, ?_, ?_⟩
  · simp [single, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact RollProof.left_safe M bounds hx ha hy seed
  · simp [single, ProgramIO.Implementation.toProgramIO,
      ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
    exact RollProof.right_safe M bounds hx hz hc hy seed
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
      congrArg (mapCell id) (RollProof.same_output M zero seed j.1)
  · intro q offset outside
    change (IO.FP.io RoundedExt.Ext).Outside vals q offset at outside
    have oY := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have oS := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "vcat" offset fun i => by
      have h : q ≠ "vcat" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (0 : Fin 3) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (RollProof.left_frame M seed q offset oS oY).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
  · intro q offset outside
    change (IO.FP.io RoundedExt.Ext).Outside vals q offset at outside
    have oY := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "out" offset fun i => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have oS := FP.DenseRoundtrip.outside_of_lanes (n := 256) q "candidate_vselect_scatter" offset fun i => by
      have h : q ≠ "candidate_vselect_scatter" ∨ offset ≠ TileShape.linearIndex [256] (i,PUnit.unit) := outside.2 (2 : Fin 3) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have oZ := FP.DenseRoundtrip.outside_of_lanes (n := 2) q "candidate_vfill" offset fun i => by
      have h : q ≠ "candidate_vfill" ∨ offset ≠ TileShape.linearIndex [2] (i,PUnit.unit) := outside.2 (1 : Fin 3) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    exact (RollProof.right_frame M seed q offset oZ oS oY).trans
      (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean RollProof.rounded_zero
#axiomsClean agree

/-- The public domain is inhabited: all BF16 input cells are zero and the
original table-admitting nearest/exact-single model is used, not a collapsed
carrier. -/
theorem legal_domain :
    ∃ r : RoundedExt.Rounding, RoundedExt.AdmitsTable r ∧
      ∃ vals : (IO.FP.io RoundedExt.Ext).Inputs,
        IO.FP.admissible vals ∧ RoundedExt.StandardInputs (IO.FP.io RoundedExt.Ext) vals ∧
        ∃ bounds seed, (IO.FP.io RoundedExt.Ext).InBounds bounds vals ∧
          (IO.FP.io RoundedExt.Ext).InputCells vals seed := by
  classical
  let vals : (IO.FP.io RoundedExt.Ext).Inputs := by
    intro i
    have h : i = (0 : Fin 1) := Fin.eq_zero i
    subst i
    exact fun _ => RoundedExt.Ext.fin 0
  let bounds : RegionName → Nat :=
    fun r => if r ∈ (IO.FP.io RoundedExt.Ext).buffers then 256 else 0
  let seed : State RoundedExt.Ext :=
    { mem := fun _ _ => Cell.mk .bf16 (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  refine ⟨RoundedExt.nearestExactSingle,RoundedExt.nearestExactSingle_admitsTable,vals,trivial,?_,bounds,seed,?_,?_⟩
  · intro i j _
    have h : i = (0 : Fin 1) := Fin.eq_zero i
    subst i
    change RoundedExt.Bounded (RoundedExt.Ext.fin 0)
    exact ⟨0,rfl,by norm_num [RoundedExt.standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      simp [bounds,h]
    · intro i j _
      have h : i = (0 : Fin 1) := Fin.eq_zero i
      subst i
      have hb : bounds "input0" = 256 := by simp [bounds, IO.FP.io, IO.core]
      change TileShape.linearIndex [256] j < bounds "input0"
      simpa [TileShape.linearIndex, TileShape.product, hb] using j.1.isLt
    · intro o j _
      have h : o = (0 : Fin 1) := Fin.eq_zero o
      subst o
      have hb : bounds "out" = 256 := by simp [bounds, IO.FP.io, IO.core]
      change TileShape.linearIndex [256] j < bounds "out"
      simpa [TileShape.linearIndex, TileShape.product, hb] using j.1.isLt
    · intro k j _
      fin_cases k
      · have hb : bounds "vcat" = 256 := by simp [bounds, IO.FP.io, IO.core]
        change TileShape.linearIndex [256] j < bounds "vcat"
        simpa [TileShape.linearIndex, TileShape.product, hb] using j.1.isLt
      · have hb : bounds "candidate_vfill" = 256 := by simp [bounds, IO.FP.io, IO.core]
        change TileShape.linearIndex [2] j < bounds "candidate_vfill"
        rw [hb]
        simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
        exact lt_trans j.1.isLt (by decide)
      · have hb : bounds "candidate_vselect_scatter" = 256 := by simp [bounds, IO.FP.io, IO.core]
        change TileShape.linearIndex [256] j < bounds "candidate_vselect_scatter"
        simpa [TileShape.linearIndex, TileShape.product, hb] using j.1.isLt
  · intro i j _
    have h : i = (0 : Fin 1) := Fin.eq_zero i
    subst i
    rfl

#axiomsClean legal_domain

end
end VeriTile.Bench.PretrainKernels.local_mtp_roll_fwd.Strict
