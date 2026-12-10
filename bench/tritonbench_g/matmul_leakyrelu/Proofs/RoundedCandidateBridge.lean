import bench.tritonbench_g.matmul_leakyrelu.FPEquiv
import bench.tritonbench_g.matmul_leakyrelu.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP.CandidateBridge
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MatmulLeakyrelu FPFused
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false
abbrev actual (r : Rounding) (pl : Plans) := FP.ScalarReduction.algebra (algebraOf r pl) pl.sums
def roundedDot (r : Rounding) (pl : Plans) : DotAcc Ext where
  apply p left right out o {batch} {m} {k} {n} a b c :=
    match dotSpec r p out (decide ((format p left).prec=24 ∧ (format p right).prec=24)) {o with outDType:=none} with
    | some spec=>dotValues r p spec pl.dots batch a b (some c)
    | none=>fun _=>.nan
  le := fun _ _=>Ext.le
abbrev adapted (r : Rounding) (pl : Plans) := backend (actual r pl) (roundedDot r pl)
private theorem dot_eq (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : Values Ext .fp32 [m,k]) (b : Values Ext .fp32 [k,n]) (c : Values Ext .real [m,n]) :
    (adapted r plans).dotAcc (some .fp32) .fp32 .fp32 .real {} (batch:=[]) a b c =
      (actual r plans).dotAcc (some .fp32) .fp32 .fp32 .real {} (batch:=[]) a b c := rfl

private theorem prelude_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    FP.Structural.run (adapted r plans) (prelude p .single) s=FP.Structural.run (actual r plans) (prelude p .single) s := by
  simp [prelude,source,typed,Pasted.matmul_kernel_candidateKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,backend]
  all_goals rfl

private theorem body_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    FP.Structural.run (adapted r plans) (body p .single) s=FP.Structural.run (actual r plans) (body p .single) s := by
  simp [body,source,typed,Pasted.matmul_kernel_candidateKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,dot_eq]
  rfl

private theorem tail_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    FP.Structural.run (adapted r plans) (epilogue p .single) s=FP.Structural.run (actual r plans) (epilogue p .single) s := by
  cases h:p.ACTIVATION <;>
    simp [epilogue,source,typed,Pasted.matmul_kernel_candidateKernel,dtype,h,ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,
      evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,numericLe,ComputeDType.eraseDType,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,backend,roundedDot]
  all_goals rfl

private theorem prelude_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b (prelude p .single) s↔Safety.traceSafeList (actual r plans) b (prelude p .single) s := by
  simp [prelude,source,typed,Pasted.matmul_kernel_candidateKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,backend]
  all_goals rfl
private theorem body_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b (body p .single) s↔Safety.traceSafeList (actual r plans) b (body p .single) s := by
  simp [body,source,typed,Pasted.matmul_kernel_candidateKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
    FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,dot_eq]
  intro _
  rfl
private theorem tail_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b (epilogue p .single) s↔Safety.traceSafeList (actual r plans) b (epilogue p .single) s := by
  cases h:p.ACTIVATION <;>
    simp [epilogue,source,typed,Pasted.matmul_kernel_candidateKernel,dtype,h,ComputeKernel.surfaceBody,FP.Structural.run,step,evalExpr,evalComputeOp,
      evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericLt,numericEq,numericLe,ComputeDType.eraseDType,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,
      Safety.addressSafe,Safety.maskActive,backend,roundedDot]
  all_goals rfl

private theorem loop_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    FP.Structural.run (adapted r plans) [.forRange "k" 0 (trips p) 1 (body p .single)] s=
      FP.Structural.run (actual r plans) [.forRange "k" 0 (trips p) 1 (body p .single)] s := by
  simp only [FP.Structural.run,step]
  have h := (range_backend_congruence (adapted r plans) (actual r plans) "k" 0 (trips p) 1
    (body p .single) (body_agree r plans p) (body_safe_agree r plans p) s).1
  rw [h]

private theorem loop_safe_agree (r : Rounding) (plans : Plans) (p : Parameters) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (adapted r plans) b [.forRange "k" 0 (trips p) 1 (body p .single)] s↔
      Safety.traceSafeList (actual r plans) b [.forRange "k" 0 (trips p) 1 (body p .single)] s := by
  have eq := range_backend_congruence (adapted r plans) (actual r plans) "k" 0 (trips p) 1
    (body p .single) (body_agree r plans p) (body_safe_agree r plans p) s
  simp only [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,step,eq.1,eq.2 b]

theorem source_agree (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (adapted r plans) (source p .single) s=exec (actual r plans) (source p .single) s ∧
      ∀ b, TraceSafe (adapted r plans) b (source p .single) s↔TraceSafe (actual r plans) b (source p .single) s := by
  have h1 := append_backend_congruence (adapted r plans) (actual r plans) (prelude p .single)
    [.forRange "k" 0 (trips p) 1 (body p .single)] (prelude_agree r plans p) (loop_agree r plans p)
    (prelude_safe_agree r plans p) (loop_safe_agree r plans p)
  have h2 := append_backend_congruence (adapted r plans) (actual r plans) (prelude p .single++[.forRange "k" 0 (trips p) 1 (body p .single)])
    (epilogue p .single) (fun t=>(h1 t).1) (tail_agree r plans p) (fun b t=>(h1 t).2 b) (tail_safe_agree r plans p) s
  constructor
  · change FP.Structural.run _ (source p .single).surfaceBody s=FP.Structural.run _ (source p .single).surfaceBody s
    rw [source_decomposition]
    exact h2.1
  · intro b
    unfold TraceSafe
    rw [source_decomposition]
    exact h2.2 b

#axiomsClean source_agree
#axiomsClean prelude_agree
#axiomsClean body_agree
#axiomsClean tail_agree
#axiomsClean prelude_safe_agree
#axiomsClean body_safe_agree
#axiomsClean tail_safe_agree
end
end VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP.CandidateBridge
