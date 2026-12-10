import bench.tritonbench_g.parallel_retention_attention.Proofs.RoundedLocal

namespace VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
open VeriTile Triton FP.Structural Kernel Fused RoundedExt
open VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages (ForwardConfig BackwardConfig DotPrimitive withDot)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
theorem forward_body_equal (M : Algebra Ext) (c : ForwardConfig) :
    CodeEq M (loopBody (FPStages.forwardKernel c) 32) (loopBody (forward c) 32) := by
  rw [split_code (loopBody (FPStages.forwardKernel c) 32) 3 2,split_code (loopBody (forward c) 32) 3 1]
  apply CodeEq.append
  · apply CodeEq.append
    · have h : (loopBody (FPStages.forwardKernel c) 32).take 3=(loopBody (forward c) 32).take 3 := rfl
      rw [h]; exact CodeEq.refl _ _
    · exact ⟨forward_local_run M c,forward_local_safe M c⟩
  · have h : (loopBody (FPStages.forwardKernel c) 32).drop 5=(loopBody (forward c) 32).drop 4 := rfl
    change CodeEq _ ((loopBody (FPStages.forwardKernel c) 32).drop 5) ((loopBody (forward c) 32).drop 4)
    rw [h]; exact CodeEq.refl _ _

theorem forward_equal (M : Algebra Ext) (c : ForwardConfig) :
    CodeEq M (FPStages.forwardKernel c).surfaceBody (forward c).surfaceBody := by
  rw [split_code (FPStages.forwardKernel c).surfaceBody 32 1,split_code (forward c).surfaceBody 32 1]
  apply CodeEq.append
  · apply CodeEq.append
    · have h : (FPStages.forwardKernel c).surfaceBody.take 32=(forward c).surfaceBody.take 32 := rfl
      rw [h]; exact CodeEq.refl _ _
    · change CodeEq _ [.forRangeInt "_" _ _ _ (loopBody (FPStages.forwardKernel c) 32)]
        [.forRangeInt "_" _ _ _ (loopBody (forward c) 32)]
      exact (signed_context (forward_body_equal M c) _ _ _ _).singleton
  · have h : (FPStages.forwardKernel c).surfaceBody.drop 33=(forward c).surfaceBody.drop 33 := rfl
    change CodeEq _ ((FPStages.forwardKernel c).surfaceBody.drop 33) ((forward c).surfaceBody.drop 33)
    rw [h]; exact CodeEq.refl _ _

theorem query_body_equal (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) :
    CodeEq M (loopBody (FPQuery.source c dq) 36) (loopBody (query c dq) 36) := by
  rw [split_code (loopBody (FPQuery.source c dq) 36) 3 2,split_code (loopBody (query c dq) 36) 3 1]
  apply CodeEq.append
  · apply CodeEq.append
    · have h : (loopBody (FPQuery.source c dq) 36).take 3=(loopBody (query c dq) 36).take 3 := rfl
      rw [h]; exact CodeEq.refl _ _
    · exact ⟨query_local_run M c dq,query_local_safe M c dq⟩
  · have h : (loopBody (FPQuery.source c dq) 36).drop 5=(loopBody (query c dq) 36).drop 4 := rfl
    change CodeEq _ ((loopBody (FPQuery.source c dq) 36).drop 5) ((loopBody (query c dq) 36).drop 4)
    rw [h]; exact CodeEq.refl _ _

theorem query_equal (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) :
    CodeEq M (FPQuery.source c dq).surfaceBody (query c dq).surfaceBody := by
  rw [split_code (FPQuery.source c dq).surfaceBody 36 1,split_code (query c dq).surfaceBody 36 1]
  apply CodeEq.append
  · apply CodeEq.append
    · have h : (FPQuery.source c dq).surfaceBody.take 36=(query c dq).surfaceBody.take 36 := rfl
      rw [h]; exact CodeEq.refl _ _
    · change CodeEq _ [.forRangeInt "_" _ _ _ (loopBody (FPQuery.source c dq) 36)]
        [.forRangeInt "_" _ _ _ (loopBody (query c dq) 36)]
      exact (signed_context (query_body_equal M c dq) _ _ _ _).singleton
  · have h : (FPQuery.source c dq).surfaceBody.drop 37=(query c dq).surfaceBody.drop 37 := rfl
    change CodeEq _ ((FPQuery.source c dq).surfaceBody.drop 37) ((query c dq).surfaceBody.drop 37)
    rw [h]; exact CodeEq.refl _ _

theorem shell_body (c : BackwardConfig) (dq : RegionName) :
    (FPBackward.shellSource c dq).surfaceBody=(FPBackward.shellSource c dq).surfaceBody.take 59++
      [((FPBackward.shellSource c dq).surfaceBody[59]?).getD (.ifThen (.constBool Bool.false) [])]++
      (FPBackward.shellSource c dq).surfaceBody.drop 60:=rfl

theorem fusedShell_body (c : BackwardConfig) (dq : RegionName) :
    (FPBackward.fusedShellSource c dq).surfaceBody=(FPBackward.fusedShellSource c dq).surfaceBody.take 59++
      [((FPBackward.fusedShellSource c dq).surfaceBody[59]?).getD (.ifThen (.constBool Bool.false) [])]++
      (FPBackward.fusedShellSource c dq).surfaceBody.drop 60:=rfl

theorem shell_original (c : BackwardConfig) (dq : RegionName) :
    (FPBackward.shellSource c dq).surfaceBody=(FPBackward.source c dq).surfaceBody := rfl

theorem shell_equal (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) :
    CodeEq M (FPBackward.source c dq).surfaceBody (FPBackward.fusedShellSource c dq).surfaceBody := by
  rw [←shell_original,shell_body,fusedShell_body]
  apply CodeEq.append
  · apply CodeEq.append
    · have same : (FPBackward.shellSource c dq).surfaceBody.take 59=
          (FPBackward.fusedShellSource c dq).surfaceBody.take 59:=rfl
      rw [same]
      exact CodeEq.refl _ _
    · have bodies : CodeEq M (loopBody (FPBackward.shellSource c dq) 59)
          (loopBody (FPBackward.fusedShellSource c dq) 59):=query_body_equal M c dq
      exact (signed_context bodies _ _ _ _).singleton
  · have same : (FPBackward.shellSource c dq).surfaceBody.drop 60=
        (FPBackward.fusedShellSource c dq).surfaceBody.drop 60:=rfl
    rw [same]
    exact CodeEq.refl _ _


theorem forward_run (M : Algebra Ext) (c : ForwardConfig) (s : State Ext) :
    FP.Structural.exec M (FPStages.forwardKernel c) s=FP.Structural.exec M (forward c) s := by
  cases h : FPStages.forwardKernel c; cases hc : forward c
  simpa only [h,hc,ComputeKernel.surfaceBody,FP.Structural.exec] using (forward_equal M c).run s

theorem forward_safe (M : Algebra Ext) (c : ForwardConfig) (cap : RegionName → Nat) (s : State Ext) :
    TraceSafe M cap (FPStages.forwardKernel c) s ↔ TraceSafe M cap (forward c) s := (forward_equal M c).safe cap s

theorem shell_run (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) (s : State Ext) :
    FP.Structural.exec M (FPBackward.source c dq) s=FP.Structural.exec M (FPBackward.fusedShellSource c dq) s := by
  cases h : FPBackward.source c dq; cases hc : FPBackward.fusedShellSource c dq
  simpa only [h,hc,ComputeKernel.surfaceBody,FP.Structural.exec] using (shell_equal M c dq).run s

theorem shell_safe (M : Algebra Ext) (c : BackwardConfig) (dq : RegionName) (cap : RegionName → Nat) (s : State Ext) :
    TraceSafe M cap (FPBackward.source c dq) s ↔ TraceSafe M cap (FPBackward.fusedShellSource c dq) s := (shell_equal M c dq).safe cap s

#axiomsClean forward_run
#axiomsClean shell_run
end
end VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
