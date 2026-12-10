import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedForwardRun
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt FPWeightProgram
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false
theorem weight_parts (r : Rounding) (plans : Plans) (h : Call) (K : Nat) (s : State Ext) :
    run (model r plans) (prefixCode h K) s = run (engine (model r plans)) (prefixCode h K) s ∧
    run (model r plans) (loopBody h K) s = run (engine (model r plans)) (loopBody h K) s ∧
    run (model r plans) (tailCode h K) s = run (engine (model r plans)) (tailCode h K) s := by
  cases mode : h.gemma
  all_goals
    simp (config := {maxSteps:=500000}) [prefixCode,loopBody,tailCode,Kernels.weightBackward,mode,
      Kernels._rms_layernorm_weight_backwardKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,Algebra.withDefaultPrecision,
      resolvePrecision,ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      State.setReg,ofFloat,toFloat,FP.Structural.store,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals try rfl

private theorem loop_match (r : Rounding) (plans : Plans) (h : Call) (K : Nat) (s : State Ext) :
    run (model r plans) [.forRangeInt "row" (.constInt 0) (.castNatToInt (.constNat h.rows)) (.constNat 1) (loopBody h K)] s =
      run (engine (model r plans)) [.forRangeInt "row" (.constInt 0) (.castNatToInt (.constNat h.rows)) (.constNat 1) (loopBody h K)] s := by
  have hh (start : Int) (s : State Ext) : rangeInt (model r plans) "row" start h.rows 1 (loopBody h K) s=
      rangeInt (engine (model r plans)) "row" start h.rows 1 (loopBody h K) s := by
    induction start using (measure (fun i : Int => ((h.rows:Int)-i).toNat)).wf.induction generalizing s with
    | h cur ih =>
      by_cases active : cur < (h.rows:Int)
      · have less : ((h.rows:Int)-(cur+1)).toNat<((h.rows:Int)-cur).toNat := by omega
        rw [rangeInt,rangeInt]
        simp only [Nat.one_ne_zero,if_false,active,if_true,(weight_parts r plans h K _).2.1]
        cases ran : run (engine (model r plans)) (loopBody h K) (s.setReg "row" .int [] (fun _=>cur)) with
        | none => rfl
        | some t => exact ih (cur+1) less t
      · simp [rangeInt,active]
  simp [run,step,evalOp_unfold,Option.bind,hh]

theorem weight_run (r : Rounding) (plans : Plans) (h : Call) (K : Nat) (s : State Ext) :
    exec (model r plans) (Kernels.weightBackward h K) s =
      exec (engine (model r plans)) (Kernels.weightBackward h K) s := by
  change run (model r plans) (Kernels.weightBackward h K).surfaceBody s = run (engine (model r plans)) (Kernels.weightBackward h K).surfaceBody s
  simp only [source_body,run_append]
  rw [(weight_parts r plans h K s).1]
  cases hrun : run (engine (model r plans)) (prefixCode h K) s with
  | none => rfl
  | some t =>
    simp only [Option.bind_some,run_append, loop_match]
    cases hloop : run (engine (model r plans)) [.forRangeInt "row" (.constInt 0) (.castNatToInt (.constNat h.rows)) (.constNat 1) (loopBody h K)] t
    · rfl
    · exact (weight_parts r plans h K _).2.2
#axiomsClean weight_parts
#axiomsClean weight_run
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
