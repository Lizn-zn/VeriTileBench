import bench.tritonbench_g.square_matrix.FPEquiv
import bench.tritonbench_g.square_matrix.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.MaskedScatter
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SquareMatrix.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.SquareMatrix
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def leftExecution (M : Algebra Ext) (n B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (square_kernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [square_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private def rightExecution (M : Algebra Ext) (n B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (square_index_commuted_kernel n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [square_index_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private theorem sameMemory (M : Algebra Ext) (n B : Nat) (s : State Ext) (pid : s.pids 0 = 0) :
    (leftExecution M n B s).val.mem = (rightExecution M n B s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, State.setReg_mem, pid, Nat.zero_mul, Nat.mul_zero, Nat.zero_add,
    Option.getD_some, decide_eq_true_eq, State.masked_scatter_memory]

private theorem safe_left (M : Algebra Ext) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds "x")
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (square_kernel n B).surfaceBody s := by
  simp [square_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem safe_right (M : Algebra Ext) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds "x")
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (square_index_commuted_kernel n B).surfaceBody s := by
  simp [square_index_commuted_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem frame_left (M : Algebra Ext) (n B : Nat) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext n B).Inputs) :
    (IO.FP.io Ext n B).Frame vals s (leftExecution M n B s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = "out"
  · right
    intro i _ hi
    let k : Fin (IO.FP.io Ext n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n B).outputMask k vals i := by
      change TileShape.linearIndex [B] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ "out" ∨ o ≠ TileShape.linearIndex [B] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (n B : Nat) (allowed : (IO.FP.io Ext n B).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (square_kernel n B) M (fun v => IO.FP.admissible n B v ∧ allowed v))
      (single (square_index_commuted_kernel n B) M (fun v => IO.FP.admissible n B v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext n B).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin B, i.val < n → i.val < bounds "x" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n B).inputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n B).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "x" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin B, i.val < n → i.val < bounds "out" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n B).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds "out" at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M n B s).val
  let b := (rightExecution M n B s).val
  have mem : a.mem = b.mem := sameMemory M n B s pid
  have frame : (IO.FP.io Ext n B).Frame vals initial a := frame_left M n B s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := square_kernel n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M n B bounds s pid hx ho
  · change ScheduleSafe bounds [{ kernel := square_index_commuted_kernel n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M n B bounds s pid hx ho
  · change runSchedule [{ kernel := square_kernel n B, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M n B s).property
  · change runSchedule [{ kernel := square_index_commuted_kernel n B, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M n B s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (n B : Nat) (R : Rules) : original n B ≡[R] candidate n B :=
  RoundedKernelPair.of_strict R.assumptions (original n B) (candidate n B) rfl rfl rfl
    (fun M allowed => agree M n B allowed)

/-- Legal zero inputs, in a rounding that admits the complete table. -/
theorem legal_inputs (n B : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n B).Inputs,
      IO.FP.admissible n B vals ∧ StandardInputs (IO.FP.io Ext n B) vals ∧
      ∃ bounds s, (IO.FP.io Ext n B).InBounds bounds vals ∧
        (IO.FP.io Ext n B).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext n B).Inputs := fun i _ => defaultValue (IO.FP.io Ext n B).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext n B).buffers then B else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change TileShape.linearIndex [B] j < B
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [B] j < B
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.SquareMatrix.RoundedFP
