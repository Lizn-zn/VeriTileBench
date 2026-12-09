import bench.tritonbench_g.matmul_kernel.Proofs.LegacyFPEquiv
import bench.tritonbench_g.matmul_kernel.FPEquiv
import bench.support.FP.Rounded.BackendCongruence
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.MatmulKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelScalar Safety
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

def dot (M : Algebra Ext) : DotAcc Ext :=
  ⟨fun prec l r o opts {batch} {m k n} a b c =>
    if l=.real ∧ r=.real ∧ o=.real then
      (M.dotAcc prec .real .real .real opts a b c).getD (fun _=>Ext.fin 0)
    else fun _=>Ext.fin 0⟩
abbrev adapted (M : Algebra Ext) := KernelSource.backend M (dot M)
def Good (M : Algebra Ext) : Prop :=
  ∀ {batch : TileShape} {m k n : Nat} (a : Values Ext .real (batch++[m,k]))
    (b : Values Ext .real (batch++[k,n])) (c : Values Ext .real (batch++[m,n])),
    M.dotAcc (some .fp32) .real .real .real {} a b c =
      some ((dot M).apply (some .fp32) .real .real .real {} a b c)
theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  intro batch m k n a b c
  rfl

theorem prelude_run (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelSource.prelude p) s = FP.Structural.run M (KernelSource.prelude p) s := by
  simp [KernelSource.prelude,KernelSource.source,KernelSource.matmul_kernel,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,natLt,Region.cast,
    integralMod,integralFloorDiv,KernelSource.backend,good]
theorem prelude_safe (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (KernelSource.prelude p) s ↔ traceSafeList M bounds (KernelSource.prelude p) s := by
  simp [KernelSource.prelude,KernelSource.source,KernelSource.matmul_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,integralMod,integralFloorDiv,KernelSource.backend,good]
theorem body_run (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelSource.body p) s = FP.Structural.run M (KernelSource.body p) s := by
  unfold Good at good
  simp [KernelSource.body,KernelSource.source,KernelSource.matmul_kernel,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,natLt,Region.cast,
    integralMod,integralFloorDiv,KernelSource.backend,good]
theorem body_safe (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (KernelSource.body p) s ↔ traceSafeList M bounds (KernelSource.body p) s := by
  unfold Good at good
  simp [KernelSource.body,KernelSource.source,KernelSource.matmul_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,integralMod,integralFloorDiv,KernelSource.backend,good]
theorem epilogue_run (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelSource.epilogue p) s = FP.Structural.run M (KernelSource.epilogue p) s := by
  simp [KernelSource.epilogue,KernelSource.source,KernelSource.matmul_kernel,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,natLt,Region.cast,
    integralMod,integralFloorDiv,KernelSource.backend,good]
theorem epilogue_safe (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (KernelSource.epilogue p) s ↔ traceSafeList M bounds (KernelSource.epilogue p) s := by
  simp [KernelSource.epilogue,KernelSource.source,KernelSource.matmul_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,integralMod,integralFloorDiv,KernelSource.backend,good]

theorem whole (M : Algebra Ext) (good : Good M) (p : Config) (s : State Ext) :
    FP.Structural.exec (adapted M) (KernelSource.source p) s = FP.Structural.exec M (KernelSource.source p) s ∧
    ∀ bounds, TraceSafe (adapted M) bounds (KernelSource.source p) s ↔ TraceSafe M bounds (KernelSource.source p) s := by
  change FP.Structural.run (adapted M) (KernelSource.source p).surfaceBody s =
    FP.Structural.run M (KernelSource.source p).surfaceBody s ∧
    ∀ bounds, traceSafeList (adapted M) bounds (KernelSource.source p).surfaceBody s ↔
      traceSafeList M bounds (KernelSource.source p).surfaceBody s
  rw [source_decomposition,List.append_assoc]
  have loop (t : State Ext) := range_backend_congruence (adapted M) M "k" 0 p.steps 1 (KernelSource.body p)
    (body_run M good p) (fun bounds t => body_safe M good p t bounds) t
  have runLoop (t : State Ext) : FP.Structural.run (adapted M) [ComputeStmt.forRange "k" 0 p.steps 1 (KernelSource.body p)] t =
      FP.Structural.run M [ComputeStmt.forRange "k" 0 p.steps 1 (KernelSource.body p)] t := by
    simp only [FP.Structural.run,FP.Structural.step,(loop t).1]
  have safeLoop (bounds : RegionName → Nat) (t : State Ext) :
      traceSafeList (adapted M) bounds [ComputeStmt.forRange "k" 0 p.steps 1 (KernelSource.body p)] t ↔
      traceSafeList M bounds [ComputeStmt.forRange "k" 0 p.steps 1 (KernelSource.body p)] t := by
    simp only [traceSafeList_unfold,stepSafe_unfold,FP.Structural.step,(loop t).1,(loop t).2 bounds]
  have suffix (t : State Ext) := append_backend_congruence (adapted M) M _ _ runLoop (epilogue_run M good p)
      safeLoop (fun bounds t=>epilogue_safe M good p t bounds) t
  exact append_backend_congruence (adapted M) M _ _ (prelude_run M good p) (fun t=>(suffix t).1)
    (fun bounds t=>prelude_safe M good p t bounds) (fun bounds t=>(suffix t).2 bounds) s
#axiomsClean good_rounded
#axiomsClean whole
end
end VeriTile.Bench.Repairs.MatmulKernel.RoundedFP
