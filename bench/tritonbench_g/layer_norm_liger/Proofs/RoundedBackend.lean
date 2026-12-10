import bench.tritonbench_g.layer_norm_liger.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.LayerNormLiger
open VeriTile Triton FP.Structural RoundedExt Safety
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
def actualSum (M : Algebra Ext) : SumPrimitive Ext where
  apply := fun p {_} ax keep xs => M.reduceSum p ax keep xs
abbrev adapted (M : Algebra Ext) := withSum M (actualSum M)
theorem f_run (M : Algebra Ext) (p : Forward.Parameters) (s : State Ext) :
    FP.Structural.exec (adapted M) (Forward.kernel p) s = FP.Structural.exec M (Forward.kernel p) s := by
  simp [FP.Structural.exec, Forward.kernel, Forward._layer_norm_forward_kernel, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, evalOffsets, store, Option.bind, ComputeDType.eraseDType, FloatDType.toTileDType,
    FloatDType.numericDType, ofFloat, toFloat, numeric, bop, numericLt, natLt, Region.cast, withSum, actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem fc_run (M : Algebra Ext) (p : Forward.Parameters) (s : State Ext) :
    FP.Structural.exec (adapted M) (Forward.candidateKernel p) s = FP.Structural.exec M (Forward.candidateKernel p) s := by
  simp [FP.Structural.exec, Forward.candidateKernel, Forward._layer_norm_forward_kernel_candidateKernel, run, step, evalExpr, evalComputeOp,
    evalOp_unfold, evalOffsets, store, Option.bind, ComputeDType.eraseDType, FloatDType.toTileDType,
    FloatDType.numericDType, ofFloat, toFloat, numeric, bop, numericLt, natLt, Region.cast, withSum, actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]

theorem f_safe (M : Algebra Ext) (p : Forward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    TraceSafe (adapted M) bounds (Forward.kernel p) s ↔ TraceSafe M bounds (Forward.kernel p) s := by
  simp [TraceSafe,Forward.kernel,Forward._layer_norm_forward_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem fc_safe (M : Algebra Ext) (p : Forward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    TraceSafe (adapted M) bounds (Forward.candidateKernel p) s ↔ TraceSafe M bounds (Forward.candidateKernel p) s := by
  simp [TraceSafe,Forward.candidateKernel,Forward._layer_norm_forward_kernel_candidateKernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem b_prelude_run (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) (Backward.prelude p) s = run M (Backward.prelude p) s := by
  simp [Backward.prelude,Backward.kernel,Backward._layer_norm_backward_kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem b_prelude_safe (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (Backward.prelude p) s ↔ traceSafeList M bounds (Backward.prelude p) s := by
  simp [Backward.prelude,Backward.kernel,Backward._layer_norm_backward_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem b_body_run (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) (Backward.body p) s = run M (Backward.body p) s := by
  simp [Backward.body,Backward.kernel,Backward._layer_norm_backward_kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem b_body_safe (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (Backward.body p) s ↔ traceSafeList M bounds (Backward.body p) s := by
  simp [Backward.body,Backward.kernel,Backward._layer_norm_backward_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem b_postlude_run (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) (Backward.postlude p) s = run M (Backward.postlude p) s := by
  simp [Backward.postlude,Backward.kernel,Backward._layer_norm_backward_kernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem b_postlude_safe (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (Backward.postlude p) s ↔ traceSafeList M bounds (Backward.postlude p) s := by
  simp [Backward.postlude,Backward.kernel,Backward._layer_norm_backward_kernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem bc_prelude_run (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) (Backward.Candidate.prelude p) s = run M (Backward.Candidate.prelude p) s := by
  simp [Backward.Candidate.prelude,Backward.candidateKernel,Backward._layer_norm_backward_kernel_candidateKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem bc_prelude_safe (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (Backward.Candidate.prelude p) s ↔ traceSafeList M bounds (Backward.Candidate.prelude p) s := by
  simp [Backward.Candidate.prelude,Backward.candidateKernel,Backward._layer_norm_backward_kernel_candidateKernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem bc_body_run (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) (Backward.Candidate.body p) s = run M (Backward.Candidate.body p) s := by
  simp [Backward.Candidate.body,Backward.candidateKernel,Backward._layer_norm_backward_kernel_candidateKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem bc_body_safe (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (Backward.Candidate.body p) s ↔ traceSafeList M bounds (Backward.Candidate.body p) s := by
  simp [Backward.Candidate.body,Backward.candidateKernel,Backward._layer_norm_backward_kernel_candidateKernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem bc_postlude_run (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) (Backward.Candidate.postlude p) s = run M (Backward.Candidate.postlude p) s := by
  simp [Backward.Candidate.postlude,Backward.candidateKernel,Backward._layer_norm_backward_kernel_candidateKernel,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,Option.bind,ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
theorem bc_postlude_safe (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) (bounds : RegionName → Nat) :
    traceSafeList (adapted M) bounds (Backward.Candidate.postlude p) s ↔ traceSafeList M bounds (Backward.Candidate.postlude p) s := by
  simp [Backward.Candidate.postlude,Backward.candidateKernel,Backward._layer_norm_backward_kernel_candidateKernel,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,Option.bind,
    ComputeDType.eraseDType,FloatDType.toTileDType,FloatDType.numericDType,ofFloat,toFloat,
    numeric,bop,numericLt,natLt,Region.cast,withSum,actualSum,
    VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages.withSum]
private theorem b_loop (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.body p)] s =
    run M [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.body p)] s ∧
    ∀ bounds, traceSafeList (adapted M) bounds [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.body p)] s ↔
      traceSafeList M bounds [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.body p)] s := by
  have eq (start stop : Int) := rangeInt_backend_congruence (adapted M) M "_" start stop 1 (Backward.body p)
    (b_body_run M p) (fun bounds t => b_body_safe M p t bounds) s
  constructor
  · simp only [run,step,evalOp_unfold]
    cases e1 : s.regs .int [] "row_start" <;> cases e2 : s.regs .int [] "row_end" <;>
      simp [e1,e2,Option.bind,eq]
  · intro bounds
    simp only [traceSafeList_unfold,stepSafe_unfold,safeOp_unfold,evalOp_unfold,step]
    cases e1 : s.regs .int [] "row_start" <;> cases e2 : s.regs .int [] "row_end" <;>
      simp [e1,e2,Option.bind,eq]

theorem b_whole (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    FP.Structural.exec (adapted M) (Backward.kernel p) s = FP.Structural.exec M (Backward.kernel p) s ∧
    ∀ bounds, TraceSafe (adapted M) bounds (Backward.kernel p) s ↔ TraceSafe M bounds (Backward.kernel p) s := by
  change FP.Structural.run (adapted M) (Backward.kernel p).surfaceBody s =
    FP.Structural.run M (Backward.kernel p).surfaceBody s ∧
    ∀ bounds, traceSafeList (adapted M) bounds (Backward.kernel p).surfaceBody s ↔
      traceSafeList M bounds (Backward.kernel p).surfaceBody s
  rw [Backward.source_split]
  apply append_backend_congruence (adapted M) M
  · intro t
    exact (append_backend_congruence (adapted M) M _ _ (b_prelude_run M p) (fun t => (b_loop M p t).1)
      (fun bounds t => b_prelude_safe M p t bounds) (fun bounds t => (b_loop M p t).2 bounds) t).1
  · exact b_postlude_run M p
  · intro bounds t
    exact (append_backend_congruence (adapted M) M _ _ (b_prelude_run M p) (fun t => (b_loop M p t).1)
      (fun bounds t => b_prelude_safe M p t bounds) (fun bounds t => (b_loop M p t).2 bounds) t).2 bounds
  · intro bounds t
    exact b_postlude_safe M p t bounds

private theorem bc_loop (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    run (adapted M) [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.Candidate.body p)] s =
    run M [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.Candidate.body p)] s ∧
    ∀ bounds, traceSafeList (adapted M) bounds [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.Candidate.body p)] s ↔
      traceSafeList M bounds [ComputeStmt.forRangeInt "_" (Op.ref .int [] "row_start") (Op.ref .int [] "row_end")
      (Op.castIntToNat (Op.castNatToInt (Op.constNat 1))) (Backward.Candidate.body p)] s := by
  have eq (start stop : Int) := rangeInt_backend_congruence (adapted M) M "_" start stop 1 (Backward.Candidate.body p)
    (bc_body_run M p) (fun bounds t => bc_body_safe M p t bounds) s
  constructor
  · simp only [run,step,evalOp_unfold]
    cases e1 : s.regs .int [] "row_start" <;> cases e2 : s.regs .int [] "row_end" <;>
      simp [e1,e2,Option.bind,eq]
  · intro bounds
    simp only [traceSafeList_unfold,stepSafe_unfold,safeOp_unfold,evalOp_unfold,step]
    cases e1 : s.regs .int [] "row_start" <;> cases e2 : s.regs .int [] "row_end" <;>
      simp [e1,e2,Option.bind,eq]

theorem bc_whole (M : Algebra Ext) (p : Backward.Parameters) (s : State Ext) :
    FP.Structural.exec (adapted M) (Backward.candidateKernel p) s = FP.Structural.exec M (Backward.candidateKernel p) s ∧
    ∀ bounds, TraceSafe (adapted M) bounds (Backward.candidateKernel p) s ↔ TraceSafe M bounds (Backward.candidateKernel p) s := by
  change FP.Structural.run (adapted M) (Backward.candidateKernel p).surfaceBody s =
    FP.Structural.run M (Backward.candidateKernel p).surfaceBody s ∧
    ∀ bounds, traceSafeList (adapted M) bounds (Backward.candidateKernel p).surfaceBody s ↔
      traceSafeList M bounds (Backward.candidateKernel p).surfaceBody s
  rw [Backward.Candidate.source_split]
  apply append_backend_congruence (adapted M) M
  · intro t
    exact (append_backend_congruence (adapted M) M _ _ (bc_prelude_run M p) (fun t => (bc_loop M p t).1)
      (fun bounds t => bc_prelude_safe M p t bounds) (fun bounds t => (bc_loop M p t).2 bounds) t).1
  · exact bc_postlude_run M p
  · intro bounds t
    exact (append_backend_congruence (adapted M) M _ _ (bc_prelude_run M p) (fun t => (bc_loop M p t).1)
      (fun bounds t => bc_prelude_safe M p t bounds) (fun bounds t => (bc_loop M p t).2 bounds) t).2 bounds
  · intro bounds t
    exact bc_postlude_safe M p t bounds

#axiomsClean f_run
#axiomsClean fc_run
#axiomsClean f_safe
#axiomsClean fc_safe
#axiomsClean b_whole
#axiomsClean bc_whole
end
end VeriTile.Bench.Repairs.LayerNormLiger
