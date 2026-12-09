import bench.tritonbench_g.swiglu_triton.FPEquiv
import bench.tritonbench_g.swiglu_triton.Proofs.PublicIO
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SwigluTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.SwigluTriton
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
private theorem same_run (M : Algebra Ext) (backward : Bool) (block cols row : Nat) (s : State Ext) :
    exec M (directSource backward block cols) (DirectTile.rowState row s) =
      exec M (directIndexCommutedSource backward block cols) (DirectTile.rowState row s) := by
  cases backward <;> simp (maxSteps := 900000) [FP.Structural.exec, directIndexCommutedSource, forwardIndexCommuted, backwardIndexCommuted, directSource, forwardKernel, backwardKernel,
      typedFwd,VeriTile.Bench.Repairs.SwigluTriton.forwardKernel,VeriTile.Bench.Repairs.SwigluTriton.forwardIndexCommuted,VeriTile.Bench.Repairs.SwigluTriton.backwardKernel,VeriTile.Bench.Repairs.SwigluTriton.backwardIndexCommuted, typedBwd, typedBwd_fp32_fp32,VeriTile.Bench.Repairs.SwigluTriton.forwardKernel,VeriTile.Bench.Repairs.SwigluTriton.forwardIndexCommuted,VeriTile.Bench.Repairs.SwigluTriton.backwardKernel,VeriTile.Bench.Repairs.SwigluTriton.backwardIndexCommuted, VeriTile.Bench.Repairs.SwigluTriton._swiglu_forward_kernel, VeriTile.Bench.Repairs.SwigluTriton._swiglu_forward_kernel_index_commutedKernel, VeriTile.Bench.Repairs.SwigluTriton._swiglu_backward_kernel, VeriTile.Bench.Repairs.SwigluTriton._swiglu_backward_kernel_index_commutedKernel, ComputeKernel.surfaceBody,
      run, step, FP.Structural.evalExpr, evalComputeOp, evalOp_unfold,
      evalOffsets, evalDeltas, store, Option.bind, ComputeDType.eraseDType,
      numeric, bop, natLt, DirectTile.rowState, ofFloat, toFloat, TileShape.axisDim,
      Region.cast, State.setReg, Nat.mul_comm]
  all_goals simp only [Int.mul_comm (row : Int) (cols : Int)]
private theorem candidate_safe {α : Type} [Inhabited α] (M : Algebra α) (backward : Bool)
    (block cols row : Nat) (s : State α) (bounds : RegionName → Nat)
    (ha : ∀ j : Fin block, j.val < cols → row*cols+j.val < bounds "A")
    (hb : ∀ j : Fin block, j.val < cols → row*cols+j.val < bounds "B")
    (hdc : backward = Bool.true → ∀ j : Fin block, j.val < cols → row*cols+j.val < bounds "DC")
    (hc : backward = Bool.false → ∀ j : Fin block, j.val < cols → row*cols+j.val < bounds "C") :
    TraceSafe M bounds (directIndexCommutedSource backward block cols) (DirectTile.rowState row s) := by
  cases backward
  all_goals
    simp (maxSteps := 900000) [TraceSafe, Safety.traceSafeList_unfold,
      Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
      Safety.addressSafe_unfold, Safety.maskActive_unfold, Safety.safeAlg_unfold,
      directIndexCommutedSource, forwardIndexCommuted, backwardIndexCommuted, directSource, forwardKernel, backwardKernel, typedFwd,VeriTile.Bench.Repairs.SwigluTriton.forwardKernel,VeriTile.Bench.Repairs.SwigluTriton.forwardIndexCommuted,VeriTile.Bench.Repairs.SwigluTriton.backwardKernel,VeriTile.Bench.Repairs.SwigluTriton.backwardIndexCommuted, typedBwd, typedBwd_fp32_fp32,VeriTile.Bench.Repairs.SwigluTriton.forwardKernel,VeriTile.Bench.Repairs.SwigluTriton.forwardIndexCommuted,VeriTile.Bench.Repairs.SwigluTriton.backwardKernel,VeriTile.Bench.Repairs.SwigluTriton.backwardIndexCommuted,
      VeriTile.Bench.Repairs.SwigluTriton._swiglu_forward_kernel, VeriTile.Bench.Repairs.SwigluTriton._swiglu_forward_kernel_index_commutedKernel, VeriTile.Bench.Repairs.SwigluTriton._swiglu_backward_kernel, VeriTile.Bench.Repairs.SwigluTriton._swiglu_backward_kernel_index_commutedKernel, ComputeKernel.surfaceBody, run, step, FP.Structural.evalExpr, evalComputeOp,
      evalOp_unfold, evalOffsets, evalDeltas, store, Option.bind, ComputeDType.eraseDType,
      numeric, bop, natLt, DirectTile.rowState, ofFloat, toFloat, TileShape.axisDim,
      Region.cast, State.setReg, ha, hb, hdc, hc]
  · simpa only [Nat.mul_comm] using And.intro ha (And.intro hb (hc rfl))
  · simpa only [Nat.mul_comm] using And.intro (hdc rfl) (And.intro ha (And.intro hb (And.intro ha hb)))


specification equivalence (backward : Bool) (block cols row : Nat) (R : Rules) :
    original backward block cols row ≡[R] candidate backward block cols row := by
  apply RoundedKernelPair.of_one_program R.assumptions (original backward block cols row) (candidate backward block cols row) rfl rfl rfl
  intro M allowed vals dom bounds bounded s cells
  change (PublicIO.io M id id backward block cols row).InBounds bounds vals at bounded
  have binding : (PublicIO.io M id id backward block cols row).InputBinding vals s := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨safe,final,ran,_,frame⟩ := PublicIO.implements M id id (DirectTile.scalar M) (fun _ _ _ _ => rfl) backward block cols row vals trivial bounds bounded s binding
  refine ⟨safe,?_,final,final,ran,?_,fun _ _ _ => rfl,frame,frame⟩
  · change ScheduleSafe bounds [_] s
    rw [scheduleSafe_singleton]
    apply candidate_safe
    · intro j active
      exact bounded.2.1 0 (j,()) active
    · intro j active
      exact bounded.2.1 1 (j,()) active
    · intro on j active
      exact bounded.2.1 2 (j,()) ⟨on,active⟩
    · intro on j active
      exact bounded.2.2.1 0 (j,()) ⟨on,active⟩
  · change runSchedule [_] s=some final
    rw [runSchedule_singleton]
    have old : exec M (directSource backward block cols) (DirectTile.rowState row s)=some final := (runSchedule_singleton _ _).symm.trans ran
    exact (same_run M backward block cols row s).symm.trans old

/-- A genuine common-table input witness for a nonempty row. -/
theorem legal_inputs (backward : Bool) (block cols row : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io backward block cols row).Inputs,
      IO.FP.admissible backward block cols row vals ∧ StandardInputs (IO.FP.io backward block cols row) vals ∧
      ∃ bounds s, (IO.FP.io backward block cols row).InBounds bounds vals ∧
        (IO.FP.io backward block cols row).InputCells vals s := by
  classical
  let vals : (IO.FP.io backward block cols row).Inputs := fun i _ => defaultValue (IO.FP.io backward block cols row).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io backward block cols row).buffers then row*cols+block+1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 3 at i
      fin_cases i
      all_goals
        have h := (show TileIndex [block] from j).1.isLt
        change row*cols+_ < bounds _
        simp [bounds,IO.FP.io,windows,PublicIO.io]
        try omega
    · intro i j _
      change Fin 3 at i
      fin_cases i
      all_goals
        have h := (show TileIndex [block] from j).1.isLt
        change row*cols+_ < bounds _
        simp [bounds,IO.FP.io,windows,PublicIO.io]
        try omega
    · intro i; exact i.elim0
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.SwigluTriton.RoundedFP
