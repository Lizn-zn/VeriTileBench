import bench.tritonbench_g.triton_mul2.FPEquiv
import bench.tritonbench_g.triton_mul2.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.MaskedScatter
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.TritonMul2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.TritonMul2
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop :=
  ∀ p d a b, M.binary p d .mul a b = M.binary p d .mul b a

private theorem roundedGood (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.mul b) = r.apply _ p d (b.mul a)
  congr 1
  cases a <;> cases b <;> simp [Ext.mul, Ext.isZero, Ext.positive, mul_comm]

private def leftExecution (M : Algebra Ext) (X O : RegionName) (n B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (mul2_kernel X O n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [mul2_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private def rightExecution (M : Algebra Ext) (X O : RegionName) (n B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (mul2_commuted_kernel X O n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [mul2_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private theorem sameMemory (M : Algebra Ext) (good : Good M) (X O : RegionName) (n B : Nat) (s : State Ext) :
    (leftExecution M X O n B s).val.mem = (rightExecution M X O n B s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    State.masked_scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : s.pids 0 * B + i.1.val < n
  · simp only [hi, ↓reduceIte]
    rw [good]
  · simp only [hi, ↓reduceIte]

private theorem safe_left (M : Algebra Ext) (X O : RegionName) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds X)
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds O) :
    Safety.traceSafeList M bounds (mul2_kernel X O n B).surfaceBody s := by
  simp [mul2_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem safe_right (M : Algebra Ext) (X O : RegionName) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds X)
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds O) :
    Safety.traceSafeList M bounds (mul2_commuted_kernel X O n B).surfaceBody s := by
  simp [mul2_commuted_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem frame_left (M : Algebra Ext) (X O : RegionName) (n B : Nat) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext X O n B).Inputs) :
    (IO.FP.io Ext X O n B).Frame vals s (leftExecution M X O n B s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = O
  · right
    intro i _ hi
    let k : Fin (IO.FP.io Ext X O n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X O n B).outputMask k vals i := by
      change TileShape.linearIndex [B] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ O ∨ o ≠ TileShape.linearIndex [B] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (good : Good M) (X O : RegionName) (n B : Nat) (allowed : (IO.FP.io Ext X O n B).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (mul2_kernel X O n B) M (fun v => IO.FP.admissible X O n B v ∧ allowed v))
      (single (mul2_commuted_kernel X O n B) M (fun v => IO.FP.admissible X O n B v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext X O n B).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin B, i.val < n → i.val < bounds X := by
    intro i hi
    let k : Fin (IO.FP.io Ext X O n B).inputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X O n B).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds X at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin B, i.val < n → i.val < bounds O := by
    intro i hi
    let k : Fin (IO.FP.io Ext X O n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X O n B).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds O at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M X O n B s).val
  let b := (rightExecution M X O n B s).val
  have mem : a.mem = b.mem := sameMemory M good X O n B s
  have frame : (IO.FP.io Ext X O n B).Frame vals initial a := frame_left M X O n B s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := mul2_kernel X O n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M X O n B bounds s pid hx ho
  · change ScheduleSafe bounds [{ kernel := mul2_commuted_kernel X O n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M X O n B bounds s pid hx ho
  · change runSchedule [{ kernel := mul2_kernel X O n B, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M X O n B s).property
  · change runSchedule [{ kernel := mul2_commuted_kernel X O n B, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M X O n B s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (X O : RegionName) (n B : Nat) (R : Rules) : original X O n B ≡[R] candidate X O n B :=
  RoundedKernelPair.of_strict_on R.assumptions (original X O n B) (candidate X O n B) rfl rfl rfl
    Good roundedGood (fun M good allowed => agree M good X O n B allowed)

/-- Legal zero inputs, in a rounding that admits the complete table. -/
theorem legal_inputs (X O : RegionName) (n B : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext X O n B).Inputs,
      IO.FP.admissible X O n B vals ∧ StandardInputs (IO.FP.io Ext X O n B) vals ∧
      ∃ bounds s, (IO.FP.io Ext X O n B).InBounds bounds vals ∧
        (IO.FP.io Ext X O n B).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext X O n B).Inputs := fun i _ => defaultValue (IO.FP.io Ext X O n B).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext X O n B).buffers then B else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change TileShape.linearIndex [B] j < bounds X
      simpa [bounds, IO.FP.io, TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [B] j < bounds O
      simpa [bounds, IO.FP.io, TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.TritonMul2.RoundedFP

namespace VeriTile.Bench.Repairs.TritonMul2.RoundedFP.Inplace
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.TritonMul2
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop :=
  ∀ p d a b, M.binary p d .mul a b = M.binary p d .mul b a

private theorem roundedGood (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  intro p d a b
  change r.apply _ p d (a.mul b) = r.apply _ p d (b.mul a)
  congr 1
  cases a <;> cases b <;> simp [Ext.mul, Ext.isZero, Ext.positive, mul_comm]

private def leftExecution (M : Algebra Ext) (X : RegionName) (n B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (mul2_inplace_kernel X n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [mul2_inplace_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private def rightExecution (M : Algebra Ext) (X : RegionName) (n B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (mul2_inplace_commuted_kernel X n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [mul2_inplace_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, State.setReg, ComputeDType.eraseDType]
  rfl

private theorem sameMemory (M : Algebra Ext) (good : Good M) (X : RegionName) (n B : Nat) (s : State Ext) :
    (leftExecution M X n B s).val.mem = (rightExecution M X n B s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    State.masked_scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : s.pids 0 * B + i.1.val < n
  · simp only [hi, ↓reduceIte]
    rw [good]
  · simp only [hi, ↓reduceIte]

private theorem safe_left (M : Algebra Ext) (X : RegionName) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds X)
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds X) :
    Safety.traceSafeList M bounds (mul2_inplace_kernel X n B).surfaceBody s := by
  simp [mul2_inplace_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem safe_right (M : Algebra Ext) (X : RegionName) (n B : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin B, i.val < n → i.val < bounds X)
    (ho : ∀ i : Fin B, i.val < n → i.val < bounds X) :
    Safety.traceSafeList M bounds (mul2_inplace_commuted_kernel X n B).surfaceBody s := by
  simp [mul2_inplace_commuted_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem frame_left (M : Algebra Ext) (X : RegionName) (n B : Nat) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext X n B).Inputs) :
    (IO.FP.io Ext X n B).Frame vals s (leftExecution M X n B s).val := by
  intro r o outside
  simp only [leftExecution, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    decide_eq_true_eq, pid, Nat.zero_mul, Nat.zero_add, Option.getD_some]
  apply State.masked_scatter_frame
  by_cases h : r = X
  · right
    intro i _ hi
    let k : Fin (IO.FP.io Ext X n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X n B).outputMask k vals i := by
      change TileShape.linearIndex [B] i < n
      simpa [TileShape.linearIndex, TileShape.product] using hi
    have hf := outside.1 k i hm
    change r ≠ X ∨ o ≠ TileShape.linearIndex [B] i at hf
    simpa [TileShape.linearIndex, TileShape.product] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (good : Good M) (X : RegionName) (n B : Nat) (allowed : (IO.FP.io Ext X n B).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (mul2_inplace_kernel X n B) M (fun v => IO.FP.admissible X n B v ∧ allowed v))
      (single (mul2_inplace_commuted_kernel X n B) M (fun v => IO.FP.admissible X n B v ∧ allowed v)) := by
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext X n B).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin B, i.val < n → i.val < bounds X := by
    intro i hi
    let k : Fin (IO.FP.io Ext X n B).inputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X n B).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds X at hb
    simpa [TileShape.linearIndex, TileShape.product] using hb
  have ho : ∀ i : Fin B, i.val < n → i.val < bounds X := by
    intro i hi
    let k : Fin (IO.FP.io Ext X n B).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext X n B).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [B] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [B] (i,PUnit.unit) < bounds X at hb
    simpa [TileShape.linearIndex,TileShape.product] using hb
  let a := (leftExecution M X n B s).val
  let b := (rightExecution M X n B s).val
  have mem : a.mem = b.mem := sameMemory M good X n B s
  have frame : (IO.FP.io Ext X n B).Frame vals initial a := frame_left M X n B s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := mul2_inplace_kernel X n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M X n B bounds s pid hx ho
  · change ScheduleSafe bounds [{ kernel := mul2_inplace_commuted_kernel X n B, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M X n B bounds s pid hx ho
  · change runSchedule [{ kernel := mul2_inplace_kernel X n B, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M X n B s).property
  · change runSchedule [{ kernel := mul2_inplace_commuted_kernel X n B, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M X n B s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (X : RegionName) (n B : Nat) (R : Rules) : original X n B ≡[R] candidate X n B :=
  RoundedKernelPair.of_strict_on R.assumptions (original X n B) (candidate X n B) rfl rfl rfl
    Good roundedGood (fun M good allowed => agree M good X n B allowed)

/-- Legal zero inputs, in a rounding that admits the complete table. -/
theorem legal_inputs (X : RegionName) (n B : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext X n B).Inputs,
      IO.FP.admissible X n B vals ∧ StandardInputs (IO.FP.io Ext X n B) vals ∧
      ∃ bounds s, (IO.FP.io Ext X n B).InBounds bounds vals ∧
        (IO.FP.io Ext X n B).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext X n B).Inputs := fun i _ => defaultValue (IO.FP.io Ext X n B).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext X n B).buffers then B else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change TileShape.linearIndex [B] j < bounds X
      simpa [bounds, IO.FP.io, TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [B] j < bounds X
      simpa [bounds, IO.FP.io, TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.TritonMul2.RoundedFP.Inplace
