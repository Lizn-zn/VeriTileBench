import bench.tritonbench_g.add_value.FPEquiv
import bench.tritonbench_g.add_value.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.Repairs.AddValue.Contiguous
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private def Good (M : Algebra Ext) : Prop :=
  (∀ p d a b, M.binary p d .add a b = M.binary p d .add b a) ∧
    M.literal (some .fp32) .real 10 = M.literal none .real 10

private theorem roundedGood (r : Rounding) (plans : Plans)
    (h : r.round none (some .fp32) .real 10 = r.round none none .real 10) :
    Good (RoundedKernelPair.backend r plans) := by
  refine ⟨?_, h⟩
  intro p d a b
  change r.apply _ p d (a.add b) = r.apply _ p d (b.add a)
  congr 1
  cases a <;> cases b <;> simp [Ext.add, add_comm]

private def leftExecution (M : Algebra Ext) (n : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalKernel n) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalKernel, puzzle1_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast]
  rfl

private def rightExecution (M : Algebra Ext) (n : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (puzzle1_commuted_kernel n) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [puzzle1_commuted_kernel, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast]
  rfl

private theorem sameMemory (M : Algebra Ext) (good : Good M) (n : Nat) (s : State Ext) :
    (leftExecution M n s).val.mem = (rightExecution M n s).val.mem := by
  simp only [leftExecution, rightExecution, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : s.pids 0 * blockSize + i.1.val < n
  · simp only [hi, ↓reduceIte]
    rw [good.1, good.2]
  · simp only [hi, ↓reduceIte]

private theorem safe_left (M : Algebra Ext) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (originalKernel n).surfaceBody s := by
  simp [originalKernel, puzzle1_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

private theorem safe_right (M : Algebra Ext) (n : Nat) (bounds : RegionName → Nat)
    (s : State Ext) (pid : s.pids 0 = 0)
    (hx : ∀ i : Fin blockSize, i.val < n → i.val < bounds "x")
    (ho : ∀ i : Fin blockSize, i.val < n → i.val < bounds "out") :
    Safety.traceSafeList M bounds (puzzle1_commuted_kernel n).surfaceBody s := by
  simp [puzzle1_commuted_kernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, pid, hx, ho, State.setReg, ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hx | exact ho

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
      (single (puzzle1_commuted_kernel n) M (fun v => IO.FP.admissible n v ∧ allowed v)) := by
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
  let a := (leftExecution M n s).val
  let b := (rightExecution M n s).val
  have mem : a.mem = b.mem := sameMemory M good n s
  have frame : (IO.FP.io Ext n).Frame vals initial a := frame_left M n s pid vals
  refine ⟨?_, ?_, a, b, ?_, ?_, ?_, frame, ?_⟩
  · change ScheduleSafe bounds [{ kernel := originalKernel n, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_left M n bounds s pid hx ho
  · change ScheduleSafe bounds [{ kernel := puzzle1_commuted_kernel n, backend := M, pids := fun _ => 0 }] initial
    rw [scheduleSafe_singleton]
    exact safe_right M n bounds s pid hx ho
  · change runSchedule [{ kernel := originalKernel n, backend := M, pids := fun _ => 0 }] initial = some a
    rw [runSchedule_singleton]; exact (leftExecution M n s).property
  · change runSchedule [{ kernel := puzzle1_commuted_kernel n, backend := M, pids := fun _ => 0 }] initial = some b
    rw [runSchedule_singleton]; exact (rightExecution M n s).property
  · intro o j hj
    change mapCell id (a.mem _ _) = mapCell id (b.mem _ _)
    rw [mem]
  · intro r o h
    rw [← mem]; exact frame r o h

/-- A sufficient condition for agreement of the actual pair is that the untagged
literal slot agrees with the explicit FP32 literal slot at 10.  Neither
format equality nor finite-input hypotheses identify these rounding slots. -/
theorem conditional_equivalence (n : Nat) :
    ((original n).pair (candidate n)).EquivalentFor
      (fun r => AdmitsTable r ∧
        r.round none (some .fp32) .real 10 = r.round none none .real 10) := by
  refine Pair.equivalentFor_of_single _ (originalKernel n) (puzzle1_commuted_kernel n)
    (fun _ => rfl) (fun _ => rfl) ?_
  intro r h plans vals adm std bounds inb initial cells
  obtain ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩ :=
    agree (RoundedKernelPair.backend r plans) (roundedGood r plans h.2)
      n (StandardInputs (IO.FP.io Ext n)) vals ⟨adm,std⟩ bounds inb initial cells
  refine ⟨sp,sq,a,b,ha,hb,fun o j active => ?_,fa,fb⟩
  have cell := out o j active
  change mapCell id (a.mem _ _) = mapCell id (b.mem _ _) at cell
  rw [RoundedKernelPair.mapCell_id_eq, RoundedKernelPair.mapCell_id_eq] at cell
  exact congrArg (mapCell ((IO.FP.io Ext n).observe o j)) cell

#axiomsClean conditional_equivalence
end
end VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP

namespace VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.AddValue.Contiguous
noncomputable section

/-- Representability in both actual literal slots is sufficient, without
changing the public contract. -/
theorem equivalence_of_literal_grid (n : Nat) :
    ((original n).pair (candidate n)).EquivalentFor
      (fun r=>AdmitsTable r ∧ (10:ℝ)∈r.grid (some .fp32) .real ∧ (10:ℝ)∈r.grid none .real) := by
  intro r h
  apply conditional_equivalence n r
  refine ⟨h.1,?_⟩
  rw [r.exactOn _ _ _ h.2.1,r.exactOn _ _ _ h.2.2]

theorem nearest_literal_grid :
    (10:ℝ)∈nearestExactSingle.grid (some .fp32) .real ∧
      (10:ℝ)∈nearestExactSingle.grid none .real := by
  constructor
  · simp [nearestExactSingle,exactSingle]
  · change VeriTile.Bench.Nearest.roundQ (format none .real).prec (format none .real).jmin 10=10 ∧
      |(10:ℝ)|<(2:ℝ)^((format none .real).emax+1)
    refine ⟨?_,?_⟩
    · have h := VeriTile.Bench.Nearest.roundQ_of_int_mul
        (p:=(format none .real).prec) (by decide) (format none .real).jmin 10 0 (by decide) (by decide)
      simpa using h
    · norm_num [format]

/-- The actual public pair is equivalent on the existing full-table
nearest/exact-single interpretation. This is not the universal headline. -/
theorem equivalence_nearestExactSingle (n : Nat) :
    ((original n).pair (candidate n)).EquivalentFor (fun r=>r=nearestExactSingle) := by
  intro r hr
  subst r
  exact equivalence_of_literal_grid n nearestExactSingle
    ⟨nearestExactSingle_admitsTable,nearest_literal_grid⟩

#axiomsClean equivalence_of_literal_grid
#axiomsClean nearest_literal_grid
#axiomsClean equivalence_nearestExactSingle
end
end VeriTile.Bench.Repairs.AddValue.Contiguous.RoundedFP
