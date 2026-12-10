import bench.tritonbench_g.matmul_triton_autotune.FPEquiv
import bench.tritonbench_g.matmul_triton_autotune.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole FPValue
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false
abbrev actual (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
/-- The old DotAcc interface can be initialized by the genuine typed rounded
    dot callback. Unsupported option combinations never occur in the source. -/
def roundedDot (r : Rounding) (plans : Plans) : DotAcc Ext where
  apply p left right out o {batch} {m} {k} {n} a b c :=
    match dotSpec r p out (decide ((format p left).prec=24 ∧ (format p right).prec=24)) {o with outDType:=none} with
    | some spec=>dotValues r p spec plans.dots batch a b (some c)
    | none=>fun _=>.nan
  le := fun _ _=>Ext.le
private abbrev adapted (r : Rounding) (plans : Plans) := backend (actual r plans) (roundedDot r plans)

private theorem dot_eq (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : Values Ext .fp32 [m,k]) (b : Values Ext .fp32 [k,n]) (c : Values Ext .real [m,n]) :
    (adapted r plans).dotAcc (some .fp32) .fp32 .fp32 .real {} (batch:=[]) a b c =
      (actual r plans).dotAcc (some .fp32) .fp32 .fp32 .real {} (batch:=[]) a b c := rfl

private theorem prelude_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (adapted r plans) (prelude p .single) s=run (actual r plans) (prelude p .single) s := by
  simp [prelude,source,typed,Pasted.matmul_kernel,dtype,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,backend]
  all_goals rfl

private theorem body_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (adapted r plans) (body p .single) s=run (actual r plans) (body p .single) s := by
  simp [body,source,typed,Pasted.matmul_kernel,dtype,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,dot_eq]
  rfl

private theorem tail_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (adapted r plans) (epilogue p .single) s=run (actual r plans) (epilogue p .single) s := by
  cases h:p.ACTIVATION <;>
    simp [epilogue,source,typed,Pasted.matmul_kernel,dtype,h,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,numericLe,ComputeDType.eraseDType,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,backend,roundedDot]
  all_goals rfl

private theorem prelude_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b (prelude p .single) s↔Safety.traceSafeList (actual r plans) b (prelude p .single) s := by
  simp [prelude,source,typed,Pasted.matmul_kernel,dtype,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,backend]
  all_goals rfl
private theorem body_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b (body p .single) s↔Safety.traceSafeList (actual r plans) b (body p .single) s := by
  simp [body,source,typed,Pasted.matmul_kernel,dtype,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,dot_eq]
  rfl
private theorem tail_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b (epilogue p .single) s↔Safety.traceSafeList (actual r plans) b (epilogue p .single) s := by
  cases h:p.ACTIVATION <;>
    simp [epilogue,source,typed,Pasted.matmul_kernel,dtype,h,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,numericLe,ComputeDType.eraseDType,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
      Safety.addressSafe,Safety.maskActive,backend,roundedDot]
  all_goals rfl

private theorem loop_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (adapted r plans) [loopStatement p .single] s=run (actual r plans) [loopStatement p .single] s := by
  rw [loop_run,loop_run]
  exact (rangeInt_backend_congruence (adapted r plans) (actual r plans) "k" 0 (loopStop p) 1
    (body p .single) (body_agree r plans p) (body_safe_agree r plans p) s).1

private theorem loop_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b [loopStatement p .single] s↔
      Safety.traceSafeList (actual r plans) b [loopStatement p .single] s := by
  have eq := (rangeInt_backend_congruence (adapted r plans) (actual r plans) "k" 0 (loopStop p) 1
    (body p .single) (body_agree r plans p) (body_safe_agree r plans p) s).2 b
  have step_eq (M : Algebra Ext) : Safety.stepSafe M b (loopStatement p .single) s =
      Safety.rangeIntSafe M b "k" 0 (loopStop p) 1 (body p .single) s := by
    simp [loopStatement,body,source,typed,Pasted.matmul_kernel,dtype,ComputeKernel.surfaceBody,
      Safety.stepSafe_unfold,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
      evalExpr,evalComputeOp,evalOp_unfold,numeric,numericLt,integralFloorDiv,bop,
      Broadcast.leftIndex,Broadcast.rightIndex,loopStop]
  have single (M : Algebra Ext) : Safety.traceSafeList M b [loopStatement p .single] s↔
      Safety.stepSafe M b (loopStatement p .single) s := by
    rw [Safety.traceSafeList_unfold]
    cases h : step M (loopStatement p .single) s <;> simp [h,Safety.traceSafeList]
  rw [single,single,step_eq,step_eq]
  exact eq

theorem source_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (adapted r plans) (source p .single) s=exec (actual r plans) (source p .single) s ∧
      ∀ b, TraceSafe (adapted r plans) b (source p .single) s↔TraceSafe (actual r plans) b (source p .single) s := by
  have h1 := append_backend_congruence (adapted r plans) (actual r plans) (prelude p .single)
    [loopStatement p .single] (prelude_agree r plans p) (loop_agree r plans p)
    (prelude_safe_agree r plans p) (loop_safe_agree r plans p)
  have h2 := append_backend_congruence (adapted r plans) (actual r plans) (prelude p .single++[loopStatement p .single])
    (epilogue p .single) (fun t=>(h1 t).1) (tail_agree r plans p) (fun b t=>(h1 t).2 b) (tail_safe_agree r plans p) s
  constructor
  · change run _ (source p .single).surfaceBody s=run _ (source p .single).surfaceBody s
    rw [source_decomposition]
    exact h2.1
  · intro b
    unfold TraceSafe
    rw [source_decomposition]
    exact h2.2 b

theorem local_actual (r : Rounding) (plans : Plans) (g : Geometry) (pid : Nat) (hp : pid<programs g.request)
    (s : State Ext) :
    ∃ final,exec (actual r plans) (source g.request.parameters .single) (instanceState g.request pid s)=some final ∧
      final.mem=(written (actual r plans) (roundedDot r plans) g.request.parameters .single (instanceState g.request pid s)).mem ∧
      Post g.request.parameters .single (instanceState g.request pid s) final
        (outputValue (actual r plans) (roundedDot r plans) g.request.parameters .single (instanceState g.request pid s)) := by
  obtain ⟨final,ran,mem,post⟩ := FPValue.correctness (actual r plans) (roundedDot r plans) g.request.parameters .single
    (instanceState g.request pid s) (Whole.source_geometry g.request pid s hp)
    (fun i j hi hj he=>(Whole.source_store_unique g.request s pid pid hp hp i j hi hj he).2)
  exact ⟨final,(source_agree r plans g.request.parameters _).1.symm.trans ran,mem,post⟩

#axiomsClean source_agree
#axiomsClean local_actual
#axiomsClean dot_eq
#axiomsClean prelude_agree
#axiomsClean body_agree
#axiomsClean tail_agree
#axiomsClean prelude_safe_agree
#axiomsClean body_safe_agree
#axiomsClean tail_safe_agree
end
end VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
