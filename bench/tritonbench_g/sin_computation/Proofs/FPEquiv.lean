import bench.tritonbench_g.sin_computation.FPEquiv
import bench.tritonbench_g.sin_computation.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.MaskedScatter
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SinComputation.Contiguous.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.SinComputation.Contiguous
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def leftExecution (M : Algebra Ext) (X O : RegionName) (n : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (sin_kernel X O n blockSize) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [sin_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private def rightExecution (M : Algebra Ext) (X O : RegionName) (n : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (sin_kernel_index_commutedKernel X O n blockSize) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [sin_kernel_index_commutedKernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private theorem sameMemory (M : Algebra Ext) (X O : RegionName) (n : Nat) (s : State Ext) (pid : s.pids 0 = 0) :
    (leftExecution M X O n s).val.mem = (rightExecution M X O n s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, State.setReg_mem, pid, Nat.zero_mul, Nat.mul_zero, Nat.zero_add,
    Option.getD_some, decide_eq_true_eq, State.masked_scatter_memory]

private theorem safe_left (M : Algebra Ext) (X O : RegionName) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds X)
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds O) :
    Safety.traceSafeList M bounds (sin_kernel X O n blockSize).surfaceBody s := by
  simp [sin_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem safe_right (M : Algebra Ext) (X O : RegionName) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds X)
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds O) :
    Safety.traceSafeList M bounds (sin_kernel_index_commutedKernel X O n blockSize).surfaceBody s := by
  simp [sin_kernel_index_commutedKernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem frame_left (M : Algebra Ext) (X O : RegionName) (n : Nat) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext X O n).Inputs) :
    (IO.FP.io Ext X O n).Frame vals s (leftExecution M X O n s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = O
  · right
    intro i _ hi
    let k : Fin (IO.FP.io Ext X O n).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X O n).outputMask k vals i := by
      change TileShape.linearIndex [blockSize] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ O ∨ o ≠ TileShape.linearIndex [blockSize] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (X O : RegionName) (n : Nat) (allowed : (IO.FP.io Ext X O n).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (sin_kernel X O n blockSize) M (fun v => IO.FP.admissible X O n v ∧ allowed v))
      (single (sin_kernel_index_commutedKernel X O n blockSize) M (fun v => IO.FP.admissible X O n v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext X O n).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds X := by
    intro i hi
    let k : Fin (IO.FP.io Ext X O n).inputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X O n).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds X at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds O := by
    intro i hi
    let k : Fin (IO.FP.io Ext X O n).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X O n).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds O at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M X O n s).val
  let b := (rightExecution M X O n s).val
  have mem : a.mem = b.mem := sameMemory M X O n s pid
  have frame : (IO.FP.io Ext X O n).Frame vals initial a := frame_left M X O n s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := sin_kernel X O n blockSize, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M X O n bounds s pid hx ho
  · change ScheduleSafe bounds [{ kernel := sin_kernel_index_commutedKernel X O n blockSize, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M X O n bounds s pid hx ho
  · change runSchedule [{ kernel := sin_kernel X O n blockSize, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M X O n s).property
  · change runSchedule [{ kernel := sin_kernel_index_commutedKernel X O n blockSize, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M X O n s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (X O : RegionName) (n : Nat) (R : Rules) : original X O n ≡[R] candidate X O n :=
  RoundedKernelPair.of_strict R.assumptions (original X O n) (candidate X O n) rfl rfl rfl
    (fun M allowed => agree M X O n allowed)

/-- Legal zero inputs, in a rounding that admits the complete table. -/
theorem legal_inputs (X O : RegionName) (n : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext X O n).Inputs,
      IO.FP.admissible X O n vals ∧ StandardInputs (IO.FP.io Ext X O n) vals ∧
      ∃ bounds s, (IO.FP.io Ext X O n).InBounds bounds vals ∧
        (IO.FP.io Ext X O n).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext X O n).Inputs := fun i _ => defaultValue (IO.FP.io Ext X O n).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext X O n).buffers then blockSize else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change TileShape.linearIndex [blockSize] j < bounds X
      simpa [bounds, IO.FP.io, TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [blockSize] j < bounds O
      simpa [bounds, IO.FP.io, TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.SinComputation.Contiguous.RoundedFP
