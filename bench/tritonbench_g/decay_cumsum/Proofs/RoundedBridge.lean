import bench.tritonbench_g.decay_cumsum.Proofs.RoundedCompatibility
namespace VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open FPProgram FPOps FPPrefix
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

private theorem loop_stmt (r : Rounding) (plans : Plans) (kind : Kind) (h : Call) (p : Phase) (scale : ℝ)
    (s : State Ext) :
    step (model r plans) (loopCode kind h p scale) s =
      step (engine (model r plans)) (loopCode kind h p scale) s ∧
    ∀ bounds,Safety.stepSafe (model r plans) bounds (loopCode kind h p scale) s ↔
      Safety.stepSafe (engine (model r plans)) bounds (loopCode kind h p scale) s := by
  have runEq := fun t=>(loop_compatible r plans kind h p scale t).1
  have safeEq := fun b t=>(loop_compatible r plans kind h p scale t).2 b
  cases kind
  · have loop := rangeInt_backend_congruence (model r plans) (engine (model r plans)) "i" 0 (p.span:Int) 1
      (loopBody .forward h p scale) runEq safeEq s
    simpa only [loopCode,step,Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold,Option.bind_some,true_and] using loop
  · have loop := rangeInt_backend_congruence (model r plans) (engine (model r plans)) "i" 0 (p.span:Int) 1
      (loopBody .prepare h p scale) runEq safeEq s
    simpa only [loopCode,step,Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold,Option.bind_some,true_and] using loop
  · have loop := rangeInt_backend_congruence (model r plans) (engine (model r plans)) "__rev_j" (0-((p.span-1:Nat):Int)) 1 1
      (loopBody .backward h p scale) runEq safeEq s
    simpa only [loopCode,step,Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold,Option.bind_some,true_and,
      numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.ofNat_eq_natCast] using loop

theorem source_compatible (r : Rounding) (plans : Plans) (kind : Kind) (h : Call) (p : Phase)
    (scale : ℝ) (s : State Ext) :
    exec (model r plans) (Kernels.source kind h p scale) s =
    exec (engine (model r plans)) (Kernels.source kind h p scale) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (Kernels.source kind h p scale) s ↔
      TraceSafe (engine (model r plans)) bounds (Kernels.source kind h p scale) s := by
  change run _ (Kernels.source kind h p scale).surfaceBody s=run _ (Kernels.source kind h p scale).surfaceBody s ∧
    ∀ bounds,Safety.traceSafeList _ bounds (Kernels.source kind h p scale).surfaceBody s ↔
      Safety.traceSafeList _ bounds (Kernels.source kind h p scale).surfaceBody s
  rw [source_body]
  apply append_backend_congruence
  · exact fun t=>(prefix_compatible r plans kind h p scale t).1
  · intro t
    rw [run,run,(loop_stmt r plans kind h p scale t).1]
    simp [run]
  · exact fun b t=>(prefix_compatible r plans kind h p scale t).2 b
  · intro b t
    simp only [Safety.traceSafeList_cons,(loop_stmt r plans kind h p scale t).1,
      (loop_stmt r plans kind h p scale t).2 b,Safety.traceSafeList_unfold]

#axiomsClean source_compatible
end
end VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
