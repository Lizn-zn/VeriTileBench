import bench.tritonbench_g.triton_conv2d_fwd.FPEquiv
import bench.tritonbench_g.triton_conv2d_fwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.LoopCongruence

namespace VeriTile.Bench.Repairs.Conv2d.RoundedFP
open VeriTile Triton FP.Structural Safety RoundedExt KernelBinding
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

def halfDot (M : Algebra Ext) : KernelHalf.Dot Ext :=
  ⟨fun p opts {batch} {m k n} a b => (M.dotTyped p .fp16 .fp16 .fp32 opts a b).getD (fun _=>Ext.fin 0)⟩
def defaultDot (M : Algebra Ext) : KernelDefault.Dot Ext :=
  ⟨fun p opts {batch} {m k n} a b => (M.dotTyped p .fp32 .fp32 .fp32 opts a b).getD (fun _=>Ext.fin 0)⟩
abbrev adapted (M : Algebra Ext) := KernelDefault.backend M (defaultDot M)
def DefaultGood (M : Algebra Ext) : Prop :=
  ∀ (tf : Bool) {batch : TileShape} {m k n : Nat}
    (a : Values Ext .fp32 (batch++[m,k])) (b : Values Ext .fp32 (batch++[k,n])),
    M.dotTyped (some .fp32) .fp32 .fp32 .fp32 {allowTF32:=some tf} a b =
      some ((defaultDot M).apply (some .fp32) {allowTF32:=some tf} a b)
def Good (M : Algebra Ext) : Prop := KernelHalf.backend M (halfDot M)=M ∧ DefaultGood M
theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  let M := RoundedKernelPair.backend r plans
  constructor
  · have he : (KernelHalf.backend M (halfDot M)).dotTyped=M.dotTyped := by
      funext pr l ri out opts batch m k n a b
      cases l <;> cases ri <;> cases out <;> rfl
    change {M with dotTyped:=(KernelHalf.backend M (halfDot M)).dotTyped}=M
    rw [he]
  · intro tf batch m k n a b
    cases tf <;> rfl
theorem prelude_run (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelDefault.prelude p) s = FP.Structural.run M (KernelDefault.prelude p) s := by
  unfold DefaultGood at good
  simp [KernelDefault.prelude,KernelDefault.wBody,KernelDefault.hBody,KernelDefault.source,KernelDefault.typed,Pasted.conv2d_forward_kernel,Pasted.conv2d_forward_shifted_kernel,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericLe,numericEq,natLt,Region.cast,
    integralMod,integralFloorDiv,KernelDefault.backend,good]
theorem prelude_safe (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (KernelDefault.prelude p) s ↔ traceSafeList M bounds (KernelDefault.prelude p) s := by
  unfold DefaultGood at good
  simp [KernelDefault.prelude,KernelDefault.wBody,KernelDefault.hBody,KernelDefault.source,KernelDefault.typed,Pasted.conv2d_forward_kernel,Pasted.conv2d_forward_shifted_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,numericLe,numericEq,natLt,Region.cast,integralMod,integralFloorDiv,KernelDefault.backend,good]
theorem cBody_run (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelDefault.cBody p) s = FP.Structural.run M (KernelDefault.cBody p) s := by
  unfold DefaultGood at good
  simp [KernelDefault.cBody,KernelDefault.wBody,KernelDefault.hBody,KernelDefault.source,KernelDefault.typed,Pasted.conv2d_forward_kernel,Pasted.conv2d_forward_shifted_kernel,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericLe,numericEq,natLt,Region.cast,
    integralMod,integralFloorDiv,KernelDefault.backend,good]
theorem cBody_safe (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (KernelDefault.cBody p) s ↔ traceSafeList M bounds (KernelDefault.cBody p) s := by
  unfold DefaultGood at good
  simp [KernelDefault.cBody,KernelDefault.wBody,KernelDefault.hBody,KernelDefault.source,KernelDefault.typed,Pasted.conv2d_forward_kernel,Pasted.conv2d_forward_shifted_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,numericLe,numericEq,natLt,Region.cast,integralMod,integralFloorDiv,KernelDefault.backend,good]
theorem epilogue_run (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelDefault.epilogue p) s = FP.Structural.run M (KernelDefault.epilogue p) s := by
  unfold DefaultGood at good
  simp [KernelDefault.epilogue,KernelDefault.wBody,KernelDefault.hBody,KernelDefault.source,KernelDefault.typed,Pasted.conv2d_forward_kernel,Pasted.conv2d_forward_shifted_kernel,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,ComputeDType.eraseDType,
    FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,numeric,bop,numericLt,numericLe,numericEq,natLt,Region.cast,
    integralMod,integralFloorDiv,KernelDefault.backend,good]
theorem epilogue_safe (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (KernelDefault.epilogue p) s ↔ traceSafeList M bounds (KernelDefault.epilogue p) s := by
  unfold DefaultGood at good
  simp [KernelDefault.epilogue,KernelDefault.wBody,KernelDefault.hBody,KernelDefault.source,KernelDefault.typed,Pasted.conv2d_forward_kernel,Pasted.conv2d_forward_shifted_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    FP.Structural.run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,FP.Structural.store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,numericLe,numericEq,natLt,Region.cast,integralMod,integralFloorDiv,KernelDefault.backend,good]

theorem wBody_congr (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelDefault.wBody p) s = FP.Structural.run M (KernelDefault.wBody p) s ∧
    ∀ bounds, traceSafeList (adapted M) bounds (KernelDefault.wBody p) s ↔ traceSafeList M bounds (KernelDefault.wBody p) s := by
  have equiv (stop : Nat) := range_backend_congruence (adapted M) M "c" 0 stop (KernelDefault.BIN p)
    (KernelDefault.cBody p) (cBody_run M good p) (fun b t=>cBody_safe M good p t b) s
  rw [KernelDefault.wBody_shape]
  constructor
  · simp only [FP.Structural.run,FP.Structural.step,evalOp_unfold]
    cases h : s.regs .nat [] "in_group_dim" <;> simp [h,Option.bind,equiv]
  · intro bounds
    simp only [traceSafeList_unfold,stepSafe_unfold,FP.Structural.step,safeOp_unfold,evalOp_unfold]
    cases h : s.regs .nat [] "in_group_dim" <;> simp [h,Option.bind,equiv]

theorem hBody_congr (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) :
    FP.Structural.run (adapted M) (KernelDefault.hBody p) s = FP.Structural.run M (KernelDefault.hBody p) s ∧
    ∀ bounds, traceSafeList (adapted M) bounds (KernelDefault.hBody p) s ↔ traceSafeList M bounds (KernelDefault.hBody p) s := by
  rw [KernelDefault.hBody_shape]
  exact counted_loop_backend_congruence (adapted M) M "w" p.kernel_width (KernelDefault.wBody p)
    (fun t=>(wBody_congr M good p t).1) (fun b t=>(wBody_congr M good p t).2 b) s

theorem defaultWhole (M : Algebra Ext) (good : DefaultGood M) (p : KernelDefault.Parameters) (s : State Ext) :
    FP.Structural.exec (adapted M) (KernelDefault.source p) s = FP.Structural.exec M (KernelDefault.source p) s ∧
    ∀ bounds, TraceSafe (adapted M) bounds (KernelDefault.source p) s ↔ TraceSafe M bounds (KernelDefault.source p) s := by
  change FP.Structural.run (adapted M) (KernelDefault.source p).surfaceBody s =
    FP.Structural.run M (KernelDefault.source p).surfaceBody s ∧
    ∀ bounds, traceSafeList (adapted M) bounds (KernelDefault.source p).surfaceBody s ↔
      traceSafeList M bounds (KernelDefault.source p).surfaceBody s
  rw [KernelDefault.decomposition,List.append_assoc]
  have loop (t : State Ext) := counted_loop_backend_congruence (adapted M) M "h" p.kernel_height (KernelDefault.hBody p)
    (fun t=>(hBody_congr M good p t).1) (fun b t=>(hBody_congr M good p t).2 b) t
  have tail (t : State Ext) := append_backend_congruence (adapted M) M _ _ (fun t=>(loop t).1)
    (epilogue_run M good p) (fun b t=>(loop t).2 b) (fun b t=>epilogue_safe M good p t b) t
  exact append_backend_congruence (adapted M) M _ _ (prelude_run M good p) (fun t=>(tail t).1)
    (fun b t=>prelude_safe M good p t b) (fun b t=>(tail t).2 b) s

theorem whole (M : Algebra Ext) (good : Good M) (p : KernelSource.Parameters) (f : Flags) (s : State Ext) :
    FP.Structural.exec (KernelGrid.backend M (halfDot M) (defaultDot M) f) (KernelSource.kernel f.fp16 p) s =
      FP.Structural.exec M (KernelSource.kernel f.fp16 p) s ∧
    ∀ bounds, TraceSafe (KernelGrid.backend M (halfDot M) (defaultDot M) f) bounds (KernelSource.kernel f.fp16 p) s ↔
      TraceSafe M bounds (KernelSource.kernel f.fp16 p) s := by
  cases hf : f.fp16
  · simpa [KernelGrid.backend,KernelSource.kernel,hf] using defaultWhole M good.2 p s
  · simp [KernelGrid.backend,KernelSource.kernel,hf,good.1]
#axiomsClean whole
#axiomsClean good_rounded
end
end VeriTile.Bench.Repairs.Conv2d.RoundedFP
