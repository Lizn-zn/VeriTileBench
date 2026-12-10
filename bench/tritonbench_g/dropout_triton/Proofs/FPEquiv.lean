import bench.tritonbench_g.dropout_triton.FPEquiv
import bench.tritonbench_g.dropout_triton.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.MaskedScatter
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.DropoutTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.DropoutTriton
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def leftExecution (M : Algebra Ext) (n : Nat) (p : ℝ) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (kernel n p) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [kernel, sourceKernel, sourceFamily, _dropoutKernel, sourceSignature, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private def rightExecution (M : Algebra Ext) (n : Nat) (p : ℝ) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (indexCommutedKernel n p) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [indexCommutedKernel, commutedSourceKernel, sourceFamily, _dropout_index_commutedKernel, sourceSignature, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private theorem sameMemory (M : Algebra Ext) (n : Nat) (p : ℝ) (s : State Ext) (pid : s.pids 0 = 0) :
    (leftExecution M n p s).val.mem = (rightExecution M n p s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, State.setReg_mem, pid, Nat.zero_mul, Nat.mul_zero, Nat.zero_add,
    Option.getD_some, decide_eq_true_eq, State.masked_scatter_memory]

private theorem safe_left (M : Algebra Ext) (n : Nat) (p : ℝ) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (hy : ∀ i : Fin blockSize, i.val < n → i.val < bounds "keep")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (kernel n p).surfaceBody s := by
  simp [kernel, sourceKernel, sourceFamily, _dropoutKernel, sourceSignature, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  try simp [State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho | (
    intro offsets hOffsets a b mask hMask hActive
    simp [bop, Broadcast.leftIndex, Broadcast.rightIndex, Nat.mul_zero] at hOffsets hMask
    cases hOffsets
    cases hMask
    have h : a.val < n := by simpa [bop, Broadcast.leftIndex, Broadcast.rightIndex] using hActive
    simpa [bop, Broadcast.leftIndex, Broadcast.rightIndex] using ho a h)

private theorem safe_right (M : Algebra Ext) (n : Nat) (p : ℝ) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (hy : ∀ i : Fin blockSize, i.val < n → i.val < bounds "keep")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (indexCommutedKernel n p).surfaceBody s := by
  simp [indexCommutedKernel, commutedSourceKernel, sourceFamily, _dropout_index_commutedKernel, sourceSignature, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, hy, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  try simp [State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact hy | exact ho | (
    intro offsets hOffsets a b mask hMask hActive
    simp [bop, Broadcast.leftIndex, Broadcast.rightIndex, Nat.mul_zero] at hOffsets hMask
    cases hOffsets
    cases hMask
    have h : a.val < n := by simpa [bop, Broadcast.leftIndex, Broadcast.rightIndex] using hActive
    simpa [bop, Broadcast.leftIndex, Broadcast.rightIndex] using ho a h)

private theorem frame_left (M : Algebra Ext) (n : Nat) (p : ℝ) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext n p).Inputs) :
    (IO.FP.io Ext n p).Frame vals s (leftExecution M n p s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = "out"
  · right
    intro i _ hi
    let k : Fin (IO.FP.io Ext n p).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n p).outputMask k vals i := by
      change TileShape.linearIndex [blockSize] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ "out" ∨ o ≠ TileShape.linearIndex [blockSize] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (n : Nat) (p : ℝ) (allowed : (IO.FP.io Ext n p).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (kernel n p) M (fun v => IO.FP.admissible n p v ∧ allowed v))
      (single (indexCommutedKernel n p) M (fun v => IO.FP.admissible n p v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext n p).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n p).inputs.length := ⟨0, by change 0 < 2; decide⟩
    have hm : (IO.FP.io Ext n p).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "x" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have hy : ∀ i : Fin blockSize, i.val < n → i.val < bounds "keep" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n p).inputs.length := ⟨1, by change 1 < 2; decide⟩
    have hm : (IO.FP.io Ext n p).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "keep" at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n p).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n p).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "out" at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M n p s).val
  let b := (rightExecution M n p s).val
  have mem : a.mem = b.mem := sameMemory M n p s pid
  have frame : (IO.FP.io Ext n p).Frame vals initial a := frame_left M n p s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := kernel n p, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M n p bounds s pid hx hy ho
  · change ScheduleSafe bounds [{ kernel := indexCommutedKernel n p, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M n p bounds s pid hx hy ho
  · change runSchedule [{ kernel := kernel n p, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M n p s).property
  · change runSchedule [{ kernel := indexCommutedKernel n p, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M n p s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (n : Nat) (p : ℝ) (R : Rules) : original n p ≡[R] candidate n p :=
  RoundedKernelPair.of_strict R.assumptions (original n p) (candidate n p) rfl rfl rfl
    (fun M allowed => agree M n p allowed)

theorem legal_inputs (n : Nat) (p : ℝ) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n p).Inputs,
      IO.FP.admissible n p vals ∧ StandardInputs (IO.FP.io Ext n p) vals ∧
      ∃ bounds s, (IO.FP.io Ext n p).InBounds bounds vals ∧
        (IO.FP.io Ext n p).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext n p).Inputs := fun i _ => defaultValue (IO.FP.io Ext n p).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r = "keep" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext n p).buffers then blockSize else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i
    · exact ⟨0, rfl, by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 2 at i
      fin_cases i <;>
        (change TileShape.linearIndex [blockSize] j < blockSize
         simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt)
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [blockSize] j < blockSize
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.DropoutTriton.RoundedFP
