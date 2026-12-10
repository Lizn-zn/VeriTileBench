import bench.tritonbench_g.vector_addition_custom.FPEquiv
import bench.tritonbench_g.vector_addition_custom.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.MaskedScatter
import bench.support.FP.Rounded.MaskedBinaryAdd

namespace VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop :=
  ∀ p d a b, M.binary p d .add a b = M.binary p d .add b a

private theorem roundedGood (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.add b) = r.apply _ p d (b.add a)
  congr 1
  cases a <;> cases b <;> simp [Ext.add, add_comm]

private def leftExecution (M : Algebra Ext) (n : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel n) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalKernel, _add_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private def rightExecution (M : Algebra Ext) (n : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (commutedKernel n) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [commutedKernel, _add_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private theorem sameMemory (M : Algebra Ext) (good : Good M) (n : Nat) (s : State Ext) :
    (leftExecution M n s).val.mem = (rightExecution M n s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    State.masked_scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : s.pids 0 * blockSize + i.1.val < n
  · simp only [hi, ↓reduceIte]
    rw [good]
  · simp only [hi, ↓reduceIte]

private theorem safe_left (M : Algebra Ext) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (hy : ∀ i : Fin blockSize, i.val < n → i.val < bounds "y")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (originalKernel n).surfaceBody s := by
  simp [originalKernel, _add_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho

private theorem safe_right (M : Algebra Ext) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (hy : ∀ i : Fin blockSize, i.val < n → i.val < bounds "y")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (commutedKernel n).surfaceBody s := by
  simp [commutedKernel, _add_commuted_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho

private theorem frame_left (M : Algebra Ext) (n : Nat) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext n).Inputs) :
    (IO.FP.io Ext n).Frame vals s (leftExecution M n s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = "out"
  · right
    intro i _ hi
    let k : Fin (IO.FP.io Ext n).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n).outputMask k vals i := by
      change TileShape.linearIndex [blockSize] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ "out" ∨ o ≠ TileShape.linearIndex [blockSize] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (good : Good M) (n : Nat) (allowed : (IO.FP.io Ext n).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (originalKernel n) M (fun v => IO.FP.admissible n v ∧ allowed v))
      (single (commutedKernel n) M (fun v => IO.FP.admissible n v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext n).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n).inputs.length := ⟨0, by change 0 < 2; decide⟩
    have hm : (IO.FP.io Ext n).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "x" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have hy : ∀ i : Fin blockSize, i.val < n → i.val < bounds "y" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n).inputs.length := ⟨1, by change 1 < 2; decide⟩
    have hm : (IO.FP.io Ext n).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "y" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "out" at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M n s).val
  let b := (rightExecution M n s).val
  have mem : a.mem = b.mem := sameMemory M good n s
  have frame : (IO.FP.io Ext n).Frame vals initial a := frame_left M n s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := originalKernel n, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M n bounds s pid hx hy ho
  · change ScheduleSafe bounds [{ kernel := commutedKernel n, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M n bounds s pid hx hy ho
  · change runSchedule [{ kernel := originalKernel n, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M n s).property
  · change runSchedule [{ kernel := commutedKernel n, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M n s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (n : Nat) (R : Rules) : original n ≡[R] candidate n :=
  RoundedKernelPair.of_strict_on R.assumptions (original n) (candidate n) rfl rfl rfl
    Good roundedGood (fun M good allowed => agree M good n allowed)

theorem legal_inputs (n : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n).Inputs,
      IO.FP.admissible n vals ∧ StandardInputs (IO.FP.io Ext n) vals ∧
      ∃ bounds s, (IO.FP.io Ext n).InBounds bounds vals ∧
        (IO.FP.io Ext n).InputCells vals s :=
  MaskedBinaryAdd.legal_inputs n blockSize

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.VectorAdditionCustom.Contiguous.RoundedFP
