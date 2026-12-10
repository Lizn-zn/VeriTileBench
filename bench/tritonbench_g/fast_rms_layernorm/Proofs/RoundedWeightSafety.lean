import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedWeightRun
import bench.tritonbench_g.fast_rms_layernorm.Proofs.NativeWeightSafety
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Safety
open FPWeightProgram FPWeightStep FPWeightLoop
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

private theorem actual_iteration_safe (r : Rounding) (plans : Plans) (h : Call) (K pid row : Nat) (initial s : State Ext)
    (bounds : RegionName → Nat) (inside : RealWeightSafety.Bounds h K pid bounds)
    (inv : Holds (model r plans) h K pid initial row s) (active : row<h.rows) :
    traceSafeList (model r plans) bounds (loopBody h K) (s.setReg "row" .int [] (fun _=>(row : Int))) := by
  cases mode : h.gemma
  all_goals
    simp (config := {maxSteps:=50000}) [loopBody,Kernels.weightBackward,Kernels._rms_layernorm_weight_backwardKernel,mode,
      ComputeKernel.surfaceBody,traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,
      safeCompute_unfold,safeOp_unfold,safeAddress_unfold,safeMask_unfold,addressSafe_unfold,
      maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
      Option.bind,engine,Algebra.withDefaultPrecision,resolvePrecision,
      ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      State.setReg,ofFloat,toFloat,inv.col,inv.mask,inv.acc,columns,masks]
  all_goals exact ⟨inside.upstream row active,inside.input row active,inside.saved row active⟩

private theorem loop_safe (r : Rounding) (plans : Plans) (h : Call) (K pid row : Nat) (initial s : State Ext)
    (bounds : RegionName → Nat) (inside : RealWeightSafety.Bounds h K pid bounds)
    (inv : Holds (model r plans) h K pid initial row s) :
    rangeIntSafe (model r plans) bounds "row" row h.rows 1 (loopBody h K) s := by
  rw [rangeIntSafe_unfold]
  by_cases active : row<h.rows
  · have hi : (row : Int)<h.rows := by exact_mod_cast active
    simp only [Nat.one_ne_zero,if_false,hi,if_true]
    refine ⟨actual_iteration_safe r plans h K pid row initial s bounds inside inv active,?_⟩
    obtain ⟨next,ran,mem,_,col,mask,acc⟩ := iteration (model r plans) h K pid row s
      (carry (model r plans) h K pid initial row) inv.col inv.mask inv.acc
    rw [(weight_parts r plans h K _).2.1,ran]
    apply loop_safe r plans h K pid (row+1) initial next bounds inside
    refine ⟨by omega,col,mask,?_,mem.trans inv.mem⟩
    rw [acc]
    congr 1
    funext i
    simp [nextAcc,carry,FPWeightReference.carry,raw,saved,inv.mem]
  · have hi : ¬(row : Int)<h.rows := by exact_mod_cast active
    simp [hi]
termination_by h.rows-row

theorem actual_weight_safe (r : Rounding) (plans : Plans) (h : Call) (K : Nat) (s : State Ext)
    (bounds : RegionName → Nat) (inside : RealWeightSafety.Bounds h K (s.pids 0) bounds) :
    TraceSafe (model r plans) bounds (Kernels.weightBackward h K) s := by
  unfold TraceSafe
  rw [source_body,List.append_assoc,traceSafeList_append]
  constructor
  · simp [prefixCode,Kernels.weightBackward,Kernels._rms_layernorm_weight_backwardKernel,ComputeKernel.surfaceBody,traceSafeList_unfold,
      stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,engine,Algebra.withDefaultPrecision,
      resolvePrecision,ComputeDType.eraseDType,numeric,natLt,numericLt,bop,Region.cast,State.setReg]
  · intro after head
    rw [(weight_parts r plans h K s).1,prefix_executes] at head
    cases head
    apply traceSafeList_cons_intro
    · simp only [stepSafe_unfold,safeExpr_unfold,safeOp_unfold,evalOp_unfold]
      exact ⟨trivial,trivial,trivial,loop_safe r plans h K (s.pids 0) 0 s _ bounds inside (initial_holds (model r plans) h K s)⟩
    · intro after ran
      obtain ⟨final,executed,inv⟩ := loop_executes (model r plans) h K (s.pids 0) s 0 _ (initial_holds (model r plans) h K s)
      have hx (start : Int) (t : State Ext) :
          rangeInt (model r plans) "row" start h.rows 1 (loopBody h K) t =
            rangeInt (engine (model r plans)) "row" start h.rows 1 (loopBody h K) t := by
        induction start using (measure (fun i : Int => ((h.rows:Int)-i).toNat)).wf.induction generalizing t with
        | h cur ih =>
          by_cases active : cur < (h.rows:Int)
          · have less : ((h.rows:Int)-(cur+1)).toNat<((h.rows:Int)-cur).toNat := by omega
            rw [rangeInt,rangeInt]
            simp only [Nat.one_ne_zero,if_false,active,if_true,(weight_parts r plans h K _).2.1]
            cases ran : run (engine (model r plans)) (loopBody h K) (t.setReg "row" .int [] (fun _=>cur)) with
            | none => rfl
            | some u => exact ih (cur+1) less u
          · simp [rangeInt,active]
      simp only [step,evalOp_unfold,Option.bind] at ran
      change rangeInt (model r plans) "row" 0 h.rows 1 (loopBody h K) (initial (model r plans) h K s)=some after at ran
      rw [hx] at ran
      have same : final=after := Option.some.inj (executed.symm.trans ran)
      subst after
      simp [tailCode,Kernels.weightBackward,Kernels._rms_layernorm_weight_backwardKernel,ComputeKernel.surfaceBody,traceSafeList_unfold,
        stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,safeAddress_unfold,
        safeMask_unfold,addressSafe_unfold,maskActive_unfold,run,step,evalExpr,evalComputeOp,
        evalOp_unfold,Option.bind,engine,Algebra.withDefaultPrecision,resolvePrecision,
        ComputeDType.eraseDType,numeric,natLt,numericLt,FP.Structural.store,State.setReg,inv.col,inv.mask,inv.acc,columns,masks,Region.cast]
      exact inside.output
#axiomsClean actual_weight_safe
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
