import bench.tritonbench_g.relu_triton_kernel.FPEquiv
import bench.tritonbench_g.relu_triton_kernel.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.MaskedScatter
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.ReluTritonKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.ReluTritonKernel
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop :=
  ∃ cmp, M.compareLe (some .fp32) .real = some cmp

private theorem roundedGood (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) :=
  ⟨Ext.le, rfl⟩

private theorem safe_left (M : Algebra Ext) (cmp : Ext → Ext → Bool)
    (hc : M.compareLe (some .fp32) .real = some cmp) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (originalKernel n).surfaceBody s := by
  simp [originalKernel, relu_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLe, numericLt, hc,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem safe_right (M : Algebra Ext) (cmp : Ext → Ext → Bool)
    (hc : M.compareLe (some .fp32) .real = some cmp) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (inlinedKernel n).surfaceBody s := by
  simp [inlinedKernel, relu_inlined_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLe, numericLt, hc,
    natLt, bop, store, Region.cast, pid, Nat.mul_zero, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem frame_left (M : Algebra Ext) (cmp : Ext → Ext → Bool) (n : Nat) (s : State Ext)
    (pid : s.pids 0 = 0) (vals : (IO.FP.io Ext n).Inputs) :
    (IO.FP.io Ext n).Frame vals s (Structural.outputState M cmp "x" "out" 0 0 1 n blockSize s) := by
  intro r o outside
  apply Structural.outputState_frame
  by_cases h : r = "out"
  · right
    intro i hi
    let k : Fin (IO.FP.io Ext n).outputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n).outputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex, TileShape.product, pid] using hi
    have hf := outside.1 k (i,PUnit.unit) hm
    change r ≠ "out" ∨ o ≠ TileShape.linearIndex [blockSize] (i,PUnit.unit) at hf
    simpa [TileShape.linearIndex, TileShape.product, pid] using hf.resolve_left (not_not_intro h)
  · exact Or.inl h

private theorem agree (M : Algebra Ext) (good : Good M) (n : Nat) (allowed : (IO.FP.io Ext n).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (originalKernel n) M (fun v => IO.FP.admissible n v ∧ allowed v))
      (single (inlinedKernel n) M (fun v => IO.FP.admissible n v ∧ allowed v)) := by
  obtain ⟨cmp,hc⟩ := good
  intro vals _ bounds inb initial _
  change (IO.FP.io Ext n).InBounds bounds vals at inb
  let s := ({initial with pids := fun _ => 0} : State Ext)
  have pid : s.pids 0 = 0 := rfl
  have hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x" := by
    intro i hi
    let k : Fin (IO.FP.io Ext n).inputs.length := ⟨0, by change 0 < 1; decide⟩
    have hm : (IO.FP.io Ext n).inputMask k vals (i,PUnit.unit) := by
      change TileShape.linearIndex [blockSize] (i,PUnit.unit) < n
      simpa [TileShape.linearIndex,TileShape.product] using hi
    have hb := inb.2.1 k (i,PUnit.unit) hm
    change TileShape.linearIndex [blockSize] (i,PUnit.unit) < bounds "x" at hb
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
  obtain ⟨a,ha,hma⟩ := Structural.source_run M cmp hc "x" "out" 0 0 1 n blockSize s
  obtain ⟨b,hb,hmb⟩ := Structural.fused_run M cmp hc "x" "out" 0 0 1 n blockSize s
  have mem : a.mem = b.mem := hma.trans hmb.symm
  have frame : (IO.FP.io Ext n).Frame vals initial a := by
    intro r o outside
    rw [hma]
    exact frame_left M cmp n s pid vals r o outside
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := originalKernel n, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M cmp hc n bounds s pid hx ho
  · change ScheduleSafe bounds [{ kernel := inlinedKernel n, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M cmp hc n bounds s pid hx ho
  · change runSchedule [{ kernel := originalKernel n, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact ha
  · change runSchedule [{ kernel := inlinedKernel n, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact hb
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

specification equivalence (n : Nat) (R : Rules) : original n ≡[R] candidate n :=
  RoundedKernelPair.of_strict_on R.assumptions (original n) (candidate n) rfl rfl rfl
    Good roundedGood (fun M good allowed => agree M good n allowed)

/-- Legal zero inputs, in a rounding that admits the complete table. -/
theorem legal_inputs (n : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext n).Inputs,
      IO.FP.admissible n vals ∧ StandardInputs (IO.FP.io Ext n) vals ∧
      ∃ bounds s, (IO.FP.io Ext n).InBounds bounds vals ∧
        (IO.FP.io Ext n).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext n).Inputs := fun i _ => defaultValue (IO.FP.io Ext n).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext n).buffers then blockSize else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change TileShape.linearIndex [blockSize] j < blockSize
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [blockSize] j < blockSize
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.ReluTritonKernel.RoundedFP
