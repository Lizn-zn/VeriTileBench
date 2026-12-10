import bench.tritonbench_g.cross_entropy2.FPEquiv
import bench.tritonbench_g.cross_entropy2.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.CrossEntropy2.Actual
open VeriTile Triton FP.Structural KernelNative
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

private theorem fold_frame {ι : Type} (f : State α → ι → State α)
    (s : State α) (xs : List ι) (r : RegionName) (o : Nat)
    (hstep : ∀ t i,(f t i).mem r o=t.mem r o) :
    (xs.foldl f s).mem r o=s.mem r o := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih => exact (ih (f s i)).trans (hstep s i)

theorem backward_executes (M : Algebra α) (p : Parameters) (initial : State α)
    (values : RuntimeArgs.Values α) (abi : RuntimeArgs.Bound p initial values) :
    ∃ final, exec M (backwardSyntax p) initial=some final ∧
      (∀ r o, (∀ lane : Fin p.block, initial.pids 1*p.block+lane.val<p.cols →
        r≠p.gradient ∨ o≠gradientOffset p initial (lane,())) → final.mem r o=initial.mem r o) := by
  cases hs : p.hasSmoothing
  all_goals by_cases owner : ownsTarget p initial
  all_goals by_cases ignored : target p initial=p.ignored
  all_goals
    simp only [ownsTarget,target,Region.cast] at owner
    simp only [target,Region.cast] at ignored
    refine ⟨?_,?_,?_⟩
    rotate_left
    · simp [FP.Structural.exec,backwardSyntax,cross_entropy_bwd_kernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,hs,ComputeKernel.surfaceBody,run,step,
        evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
        numeric,numericEq,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
        State.setReg,FP.Structural.store,Region.cast,owner,ignored,abi.logitScale,abi.smoothing,abi.squareScale,abi.totalClasses]
      rfl
    · intro r o miss
      refine Eq.trans (fold_frame _ _ _ r o ?_) ?_
      · intro t lane
        by_cases active : initial.pids 1*p.block+lane.1.val<p.cols
        · simp only [active,if_true]
          have h := miss lane.1 active
          have no : ¬ (r=p.gradient ∧ o=gradientOffset p initial lane) := by
            intro eq
            exact h.elim (fun hn=>hn eq.1) (fun hn=>hn eq.2)
          simp only [State.write]
          apply if_neg
          exact no
        · simp [active]
      · rfl

theorem forward_executes (M : Algebra α) (p : Parameters) (initial : State α)
    (positive : 0<p.block) (separate : p.lse≠p.logits)
    (values : RuntimeArgs.Values α) (abi : RuntimeArgs.Bound p initial values) :
    ∃ final, exec M (forwardSyntax p) initial=some final ∧
      ∃ lse loss zloss : FP.Structural.Cell α,
        final.mem=(((initial.write p.lse (p.lseBase+initial.pids 1*p.rows+initial.pids 0) lse).write p.loss
          (p.lossBase+initial.pids 1*p.rows+initial.pids 0) loss).write p.zLoss
          (p.zLossBase+initial.pids 1*p.rows+initial.pids 0) zloss).mem := by
  classical
  cases hs : p.hasSmoothing <;> cases sp : p.split
  all_goals by_cases owner : ownsTarget p initial
  all_goals by_cases ignored : target p initial=p.ignored
  all_goals by_cases hit : owns p initial
  all_goals
    have condition := hit
    simp only [owns,lt_min_iff,target,Region.cast] at condition
    simp only [ownsTarget,target,Region.cast] at owner
    simp only [target,Region.cast] at ignored
    refine ⟨?_,?_,?_,?_,?_,?_⟩
    rotate_left
    · simp [FP.Structural.exec,forwardSyntax,cross_entropy_fwd_kernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,hs,sp,ComputeKernel.surfaceBody,run,step,
        evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
        numeric,numericEq,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
        State.setReg,FP.Structural.store,Region.cast,owner,ignored,condition,abi.logitScale,abi.smoothing,abi.squareScale,abi.totalClasses,
        TileShape.axisDim,positive,Function.comp_def,State.write,separate,separate.symm]
      rfl
    rotate_left 3
    · rfl

#axiomsClean forward_executes
#axiomsClean backward_executes

end
end VeriTile.Bench.Repairs.CrossEntropy2.Actual
