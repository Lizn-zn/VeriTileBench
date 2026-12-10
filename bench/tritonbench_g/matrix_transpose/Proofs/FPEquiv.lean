import bench.tritonbench_g.matrix_transpose.FPEquiv
import bench.tritonbench_g.matrix_transpose.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.MatrixTranspose.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SingleLaunch
open VeriTile.Bench.TritonBenchG.MatrixTranspose
open scoped VeriTile.Spec
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

private theorem safe_left (M : Algebra Ext) (m d : Nat) (h : InputContract m d)
    (bounds : RegionName → Nat) (s : State Ext)
    (hx : m*d ≤ bounds "matrix") (ho : m*d ≤ bounds "out") :
    Safety.traceSafeList M bounds (kernelKernel "matrix" "out" m d).surfaceBody s := by
  have hd : 1 ≤ d := h.positive.2
  have hm : 1 ≤ m := h.positive.1
  simp [kernelKernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, State.setReg, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Nat.max_eq_left hd, Nat.max_eq_left hm]
  constructor
  · intro i j
    exact lt_of_lt_of_le (Indices.flat_bound m d i.val j.val i.isLt j.isLt) hx
  · intro i j
    exact lt_of_lt_of_le (Indices.flat_bound d m i.val j.val i.isLt j.isLt) (by simpa [Nat.mul_comm] using ho)

private theorem safe_right (M : Algebra Ext) (m d : Nat) (h : InputContract m d)
    (bounds : RegionName → Nat) (s : State Ext)
    (hx : m*d ≤ bounds "matrix") (ho : m*d ≤ bounds "out") :
    Safety.traceSafeList M bounds (kernel_index_commutedKernel "matrix" "out" m d).surfaceBody s := by
  have hd : 1 ≤ d := h.positive.2
  have hm : 1 ≤ m := h.positive.1
  simp [kernel_index_commutedKernel, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress,
    Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind, numeric, numericLt,
    natLt, bop, store, Region.cast, State.setReg, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Nat.max_eq_left hd, Nat.max_eq_left hm,
    Nat.mul_comm]
  constructor
  · intro i j
    exact lt_of_lt_of_le (by simpa only [Nat.mul_comm] using Indices.flat_bound m d i.val j.val i.isLt j.isLt) hx
  · intro i j
    exact lt_of_lt_of_le (by simpa only [Nat.mul_comm] using Indices.flat_bound d m i.val j.val i.isLt j.isLt) ho

private theorem agree (M : Algebra Ext) (m d : Nat)
    (allowed : (IO.FP.io Ext m d).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (kernelKernel "matrix" "out" m d) M (fun v => IO.FP.admissible m d v ∧ allowed v))
      (single (kernel_index_commutedKernel "matrix" "out" m d) M (fun v => IO.FP.admissible m d v ∧ allowed v)) := by
  intro vals hdom bounds inb initial _
  change InputContract m d ∧ allowed vals at hdom
  -- The public input contract is exactly the positive/full-plane transpose contract.
  change (IO.FP.io Ext m d).InBounds bounds vals at inb
  let s : State Ext := { initial with pids := fun _ => 0 }
  have hx : m*d ≤ bounds "matrix" := by
    by_contra hn
    have hlt : bounds "matrix" < m*d := by omega
    let p : Fin (IO.FP.io Ext m d).inputs.length := ⟨0, by change 0 < 1; decide⟩
    let i : TileIndex [m*d] := (⟨bounds "matrix",hlt⟩, PUnit.unit)
    have h := inb.2.1 p i trivial
    change TileShape.linearIndex [m*d] i < bounds "matrix" at h
    simp [TileShape.linearIndex, TileShape.product, i] at h
  have ho : m*d ≤ bounds "out" := by
    by_contra hn
    have hlt : bounds "out" < d*m := by rw [Nat.mul_comm]; omega
    let p : Fin (IO.FP.io Ext m d).outputs.length := ⟨0, by change 0 < 1; decide⟩
    let i : TileIndex [d*m] := (⟨bounds "out",hlt⟩, PUnit.unit)
    have h := inb.2.2.1 p i trivial
    change TileShape.linearIndex [d*m] i < bounds "out" at h
    simp [TileShape.linearIndex, TileShape.product, i] at h
  let a := FPBits.execution (KernelFP.parameters m d) s
  have ha := FPBits.execute M Bool.false (KernelFP.parameters m d) s
  have hb := FPBits.execute M Bool.true (KernelFP.parameters m d) s
  have frame : (IO.FP.io Ext m d).Frame vals initial a := by
    intro r o outside
    apply FPBits.frame (KernelFP.parameters m d) s r o
    by_cases hr : r = "out"
    · right
      intro j hj
      have hbound : FPBits.outputOffset (KernelFP.parameters m d) j < d*m := by
        simpa [FPBits.outputOffset, KernelFP.parameters,
          Nat.max_eq_left (show 1 ≤ m from hdom.1.positive.1)] using
          Indices.flat_bound d m j.1.val j.2.1.val j.1.isLt j.2.1.isLt
      let p : Fin (IO.FP.io Ext m d).outputs.length := ⟨0, by change 0 < 1; decide⟩
      let i : TileIndex [d*m] := (⟨FPBits.outputOffset (KernelFP.parameters m d) j,hbound⟩, PUnit.unit)
      have h := outside.1 p i trivial
      change r ≠ "out" ∨ o ≠ TileShape.linearIndex [d*m] i at h
      have hn : o ≠ FPBits.outputOffset (KernelFP.parameters m d) j := by
        simpa [TileShape.linearIndex, TileShape.product, i] using h.resolve_left (not_not_intro hr)
      first | exact hn hj | exact hn hj.symm
    · exact Or.inl hr
  refine ⟨?_,?_,a,a,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [{kernel := kernelKernel "matrix" "out" m d, backend := M, pids := fun _ => 0}] initial
    rw [scheduleSafe_singleton]
    exact safe_left M m d hdom.1 bounds s hx ho
  · change ScheduleSafe bounds [{kernel := kernel_index_commutedKernel "matrix" "out" m d, backend := M, pids := fun _ => 0}] initial
    rw [scheduleSafe_singleton]
    exact safe_right M m d hdom.1 bounds s hx ho
  · change runSchedule [{kernel := kernelKernel "matrix" "out" m d, backend := M, pids := fun _ => 0}] initial = some a
    rw [runSchedule_singleton]
    exact ha
  · change runSchedule [{kernel := kernel_index_commutedKernel "matrix" "out" m d, backend := M, pids := fun _ => 0}] initial = some a
    rw [runSchedule_singleton]
    exact hb
  · intro o j active
    rfl

specification equivalence (m d : Nat) (R : Rules) : original m d ≡[R] candidate m d :=
  RoundedKernelPair.of_strict R.assumptions (original m d) (candidate m d) rfl rfl rfl
    (fun M allowed => agree M m d allowed)

theorem legal_inputs (m d : Nat) (h : InputContract m d) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io Ext m d).Inputs,
      IO.FP.admissible m d vals ∧ StandardInputs (IO.FP.io Ext m d) vals ∧
      ∃ bounds s, (IO.FP.io Ext m d).InBounds bounds vals ∧
        (IO.FP.io Ext m d).InputCells vals s := by
  classical
  let vals : (IO.FP.io Ext m d).Inputs := fun i _ => defaultValue (IO.FP.io Ext m d).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .fp16 (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io Ext m d).buffers then m*d else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, h, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change TileShape.linearIndex [m*d] j < m*d
      simpa [TileShape.linearIndex, TileShape.product] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change TileShape.linearIndex [d*m] j < m*d
      simpa [TileShape.linearIndex, TileShape.product, Nat.mul_comm] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.MatrixTranspose.RoundedFP
