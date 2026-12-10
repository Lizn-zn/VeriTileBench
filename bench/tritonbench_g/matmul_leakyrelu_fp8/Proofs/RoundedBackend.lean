import bench.tritonbench_g.matmul_leakyrelu_fp8.FPEquiv
import bench.tritonbench_g.matmul_leakyrelu_fp8.Proofs.LegacyFPEquiv
import bench.tritonbench_g.matmul_leakyrelu_fp8.Proofs.GridSafety
import bench.support.FP.Rounded.BackendCongruence
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.Actual
open VeriTile Triton FP.Structural RoundedExt MatmulLeakyreluFp8 MatmulLeakyreluFp8.Checked Execution Safety
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false

def dot (M : Algebra Ext) : DotAcc Ext where
  apply := fun prec l r o opts {batch} {m k n} a b c =>
    if l=.real ∧ r=.real ∧ o=.real then
      (M.dotAcc prec .real .real .real opts a b c).getD (fun _=>Ext.fin 0)
    else fun _=>Ext.fin 0
  le := fun _ _ => Ext.le
abbrev adapted (M : Algebra Ext) := Execution.backend M (dot M)

structure Good (M : Algebra Ext) : Prop where
  dot : ∀ {batch : TileShape} {m k n : Nat} (a : Values Ext .real (batch++[m,k]))
    (b : Values Ext .real (batch++[k,n])) (c : Values Ext .real (batch++[m,n])),
    M.dotAcc (some .fp32) .real .real .real {} a b c =
      some ((Actual.dot M).apply (some .fp32) .real .real .real {} a b c)
  compare : ∀ p d,M.compareLe p d=some Ext.le
  mul : Pair.MulCommutes M

theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  constructor
  · intro batch m k n a b c; rfl
  · intro p d; rfl
  · intro x y
    change r.apply none (some .fp32) .real (x.mul y)=r.apply none (some .fp32) .real (y.mul x)
    have h : x.mul y=y.mul x := by
      cases x <;> cases y <;> simp [Ext.mul,Ext.isZero,Ext.positive,mul_comm,Bool.or_comm,Bool.beq_comm]
    rw [h]

private theorem prelude_run (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    run (adapted M) (prelude p b) s=run M (prelude p b) s := by
  simp [prelude,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,
    integralMod,integralFloorDiv,Execution.backend,g.compare,Actual.dot]

private theorem prelude_safe (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) (bounds : RegionName→Nat) :
    traceSafeList (adapted M) bounds (prelude p b) s ↔ traceSafeList M bounds (prelude p b) s := by
  simp [prelude,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,
    integralMod,integralFloorDiv,Execution.backend,g.compare,Actual.dot]

private theorem body_congr (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    run (adapted M) (body p b) s=run M (body p b) s ∧
      ∀ bounds,traceSafeList (adapted M) bounds (body p b) s ↔ traceSafeList M bounds (body p b) s := by
  have hd : ∀ (a : Values Ext .real [128,64]) (b : Values Ext .real [64,256]) (c : Values Ext .real [128,256]),
      M.dotAcc (some .fp32) .real .real .real (batch:=[]) {} a b c =
      some ((dot M).apply (some .fp32) .real .real .real {} (batch:=[]) a b c) :=
    g.dot (batch:=[]) (m:=128) (k:=64) (n:=256)
  let preCode := (body p b).take 6
  let dotCode := (body p b).drop 6
  have rr (t : State Ext) : run (adapted M) preCode t=run M preCode t := by
    simp [preCode,body,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,
      ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,integralMod,integralFloorDiv,Execution.backend]
  have ss (bounds : RegionName→Nat) (t : State Ext) :
      traceSafeList (adapted M) bounds preCode t ↔ traceSafeList M bounds preCode t := by
    simp [preCode,body,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
      numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,integralMod,integralFloorDiv,Execution.backend]
  have rd (t : State Ext) : run (adapted M) dotCode t=run M dotCode t := by
    simp [dotCode,body,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      FloatDType.toTileDType,ofFloat,toFloat,Execution.backend,hd]
    all_goals rfl
  have sd (bounds : RegionName→Nat) (t : State Ext) :
      traceSafeList (adapted M) bounds dotCode t ↔ traceSafeList M bounds dotCode t := by
    simp [dotCode,body,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      FloatDType.toTileDType,ofFloat,toFloat,Execution.backend,hd]
    all_goals rfl
  have eq : preCode++dotCode=body p b := List.take_append_drop _ _
  simpa only [eq] using append_backend_congruence (adapted M) M preCode dotCode rr rd ss sd s
private theorem body_run (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    run (adapted M) (body p b) s=run M (body p b) s := (body_congr M g p b s).1
private theorem body_safe (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) (bounds : RegionName→Nat) :
    traceSafeList (adapted M) bounds (body p b) s ↔ traceSafeList M bounds (body p b) s := (body_congr M g p b s).2 bounds

private theorem epi_run (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    run (adapted M) (epilogue p b) s=run M (epilogue p b) s := by
  cases he : p.enabled <;>
    simp [epilogue,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
      FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,
      integralMod,integralFloorDiv,Execution.backend,g.dot,g.compare,Actual.dot,he]

private theorem epi_safe (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) (bounds : RegionName→Nat) :
    traceSafeList (adapted M) bounds (epilogue p b) s ↔ traceSafeList M bounds (epilogue p b) s := by
  cases he : p.enabled <;>
    simp [epilogue,source,TypedSource.kernel,Pasted.matmul_kernel,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
      FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,
      integralMod,integralFloorDiv,Execution.backend,g.dot,g.compare,Actual.dot,he]

theorem whole (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    exec (adapted M) (source p b) s=exec M (source p b) s ∧
    ∀ bounds, TraceSafe (adapted M) bounds (source p b) s ↔ TraceSafe M bounds (source p b) s := by
  change run (adapted M) (source p b).surfaceBody s=run M (source p b).surfaceBody s ∧
    ∀ bounds,traceSafeList (adapted M) bounds (source p b).surfaceBody s ↔ traceSafeList M bounds (source p b).surfaceBody s
  rw [source_decomposition,List.append_assoc]
  let code : List ComputeStmt := [.forRangeInt "k" (.constInt 0) (.ref .int [] "k_tiles") (.constNat 1) (body p b)]
  have lr (t : State Ext) : run (adapted M) code t=run M code t := by
    unfold code
    simp only [run,step,evalOp_unfold]
    cases h : t.regs .int [] "k_tiles" with
    | none => rfl
    | some bound =>
      have eq := (rangeInt_backend_congruence (adapted M) M "k" 0 (bound ()) 1 (body p b)
        (body_run M g p b) (fun bounds t=>body_safe M g p b t bounds) t).1
      simp [Option.bind,eq]
  have ls (bounds : RegionName→Nat) (t : State Ext) :
      traceSafeList (adapted M) bounds code t ↔ traceSafeList M bounds code t := by
    unfold code
    simp only [traceSafeList_unfold,stepSafe_unfold,safeOp_unfold,step,evalOp_unfold]
    cases h : t.regs .int [] "k_tiles" with
    | none => simp [h]
    | some bound =>
      simp only [h,true_and,Option.bind_some]
      have z := rangeInt_backend_congruence (adapted M) M "k" 0 (bound ()) 1 (body p b)
        (body_run M g p b) (fun bounds t=>body_safe M g p b t bounds) t
      simp [Option.bind,z.1,z.2 bounds]
  have suffix := append_backend_congruence (adapted M) M code (epilogue p b) lr (epi_run M g p b) ls
    (fun bounds t=>epi_safe M g p b t bounds)
  exact append_backend_congruence (adapted M) M _ _ (prelude_run M g p b) (fun t=>(suffix t).1)
    (fun bounds t=>prelude_safe M g p b t bounds) (fun bounds t=>(suffix t).2 bounds) s

private theorem candidate_epi_run (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    run (adapted M) (Pair.suffix p b) s=run M (Pair.suffix p b) s := by
  cases he : p.enabled <;>
    simp [Pair.suffix,Pair.candidate,TypedSource.rightSlope,Pasted.matmul_kernel_candidateKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
      FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,
      integralMod,integralFloorDiv,Execution.backend,g.dot,g.compare,Actual.dot,he]

private theorem candidate_epi_safe (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) (bounds : RegionName→Nat) :
    traceSafeList (adapted M) bounds (Pair.suffix p b) s ↔ traceSafeList M bounds (Pair.suffix p b) s := by
  cases he : p.enabled <;>
    simp [Pair.suffix,Pair.candidate,TypedSource.rightSlope,Pasted.matmul_kernel_candidateKernel,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
      FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericEq,numericLe,natLt,Region.cast,
      integralMod,integralFloorDiv,Execution.backend,g.dot,g.compare,Actual.dot,he]


theorem pair_congr (M : Algebra Ext) (g : Good M) (p : Problem) (b : Buffers) (s : State Ext) :
    exec M (source p b) s=exec M (Pair.candidate p b) s ∧
    ∀ bounds,TraceSafe M bounds (source p b) s ↔ TraceSafe M bounds (Pair.candidate p b) s := by
  have er (t : State Ext) : run M (epilogue p b) t=run M (Pair.suffix p b) t :=
    (epi_run M g p b t).symm.trans ((Pair.epilogue_equal M (dot M) g.mul p b t).trans (candidate_epi_run M g p b t))
  have eqsafe (t : State Ext) (bounds : RegionName→Nat) :
    traceSafeList M bounds (epilogue p b) t ↔ traceSafeList M bounds (Pair.suffix p b) t :=
    (epi_safe M g p b t bounds).symm.trans ((Pair.epilogue_safety_equal M (dot M) g.mul p b bounds t).trans
      (candidate_epi_safe M g p b t bounds))
  constructor
  · change run M (source p b).surfaceBody s=run M (Pair.candidate p b).surfaceBody s
    rw [Pair.original_decomposition,Pair.candidate_decomposition,run_append,run_append]
    congr 1; funext t; exact er t
  · intro bounds
    unfold TraceSafe
    rw [Pair.original_decomposition,Pair.candidate_decomposition,traceSafeList_append,traceSafeList_append]
    exact and_congr_right (fun _=>forall_congr' (fun t=>imp_congr_right (fun _=>eqsafe t bounds)))

#axiomsClean pair_congr
#axiomsClean good_rounded
#axiomsClean whole
end
end VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.Actual
