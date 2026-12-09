import bench.tritonbench_g.fast_ce_loss.Proofs.KernelBackward
import VeriTile.Triton.Float.StructuralSafety

/-! Actual backward success, access safety and the complete in-place write frame. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.ActualBackward
open VeriTile.Triton FP.Structural KernelSource KernelModel KernelExecution
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option maxErrors 8
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

/-- The actual in-place backward source loads the saved LSE and active tile;
the ignored-label branch does not load the upstream gradient. -/
theorem backward_safe (M : Algebra α) (bounds : RegionName → Nat) (p : Parameters)
    (initial : State α)
    (labelBound : initial.pids 0 < bounds p.labels.cast)
    (logitsBound : ∀ lane : Fin p.block, initial.pids 1*p.block+lane.val < p.vocab →
      initial.pids 0*p.logitsStride+(initial.pids 1*p.block+lane.val) < bounds p.logits)
    (upstreamBound : label p initial ≠ -100 →
      initial.pids 0*p.upstreamStride < bounds p.upstream)
    (lseBound : initial.pids 0 < bounds p.lse) :
    TraceSafe (M) bounds (backward p) initial := by
  classical
  cases hc : p.hasSoftcap <;> cases hs : p.hasScaling
  all_goals
    by_cases ignored : label p initial = -100
    all_goals
      have readIgnored := ignored
      simp only [label,Region.cast] at readIgnored
      simp [TraceSafe,backward,TypedSource._cross_entropy_backwardKernel,hc,hs,ComputeKernel.surfaceBody,
        Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
        Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
        Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
        run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
        ComputeDType.eraseDType,
        numeric,natLt,numericLt,numericLe,numericEq,bop,ofFloat,toFloat,Region.cast,
        State.setReg,FP.Structural.store,TileShape.axisDim,Function.comp_def,
        readIgnored,labelBound,lseBound,logitsBound,ignored,upstreamBound]
      exact ⟨labelBound,logitsBound⟩

/-- Constructive actual execution, preserving the full exterior memory. -/
theorem backward_complete (M : Algebra α) (p : Parameters) (initial : State α) :
    ∃ final, FP.Structural.exec M (backward p) initial=some final ∧
      ∀ r o,(∀ lane : Fin p.block, initial.pids 1*p.block+lane.val<p.vocab →
          r≠p.logits ∨ o≠gradientOffset p initial (lane,PUnit.unit)) →
        final.mem r o=initial.mem r o := by
  classical
  cases hc : p.hasSoftcap <;> cases hs : p.hasScaling
  all_goals
    by_cases ignored : label p initial = -100
    all_goals
      have readIgnored := ignored
      simp only [label,Region.cast] at readIgnored
      refine ⟨?_,?_,?_⟩
      rotate_left
      · simp [FP.Structural.exec,backward,TypedSource._cross_entropy_backwardKernel,hc,hs,ComputeKernel.surfaceBody,
          run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
          ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,numericEq,bop,ofFloat,toFloat,Region.cast,
          State.setReg,FP.Structural.store,Function.comp_def,readIgnored]
        rfl
      · intro r o miss
        apply State.masked_scatter_frame
        by_cases same : r=p.logits
        · right
          intro lane _ active
          exact (miss lane.1 active).resolve_left (not_not_intro same)
        · exact Or.inl same

#axiomsClean backward_complete
#axiomsClean backward_safe
end
end VeriTile.Bench.Repairs.FastCeLoss.ActualBackward
