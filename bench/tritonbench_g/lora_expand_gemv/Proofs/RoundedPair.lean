import bench.tritonbench_g.lora_expand_gemv.Proofs.LegacyFPEquiv

/-! Reuse the exact source decomposition from LegacyFPEquiv, with arbitrary
backend carrier rather than the original native Word interpretation. -/
namespace VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.ActualPair
open VeriTile.Triton FP.Structural FPValue LoraIO Pair
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]
theorem site_run (A : Algebra α) (g : Geometry) (positive : 0<g.N) (s : State α) :
    step A (originalSite g) s=step A (candidateSite g) s := by
  have one := length_one g positive
  change (g.N+g.N-1)/g.N=1 at one
  simp [originalSite,candidateSite,active,fullSource,unitSplitSource,
    Geometry.parameters,ComputeKernel.surfaceBody,VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.fullSource,VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_kernel,VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.inputFormat,VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.weightFormat,VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_unit_split_kernel,VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.source,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,one]
  unfold bop
  simp [Broadcast.leftIndex,Broadcast.rightIndex,one]

theorem site_safe (A : Algebra α) (g : Geometry) (bounds : RegionName → Nat) (s : State α) :
    Safety.stepSafe A bounds (originalSite g) s ↔ Safety.stepSafe A bounds (candidateSite g) s := by
  simp [originalSite,candidateSite,active,fullSource,unitSplitSource,
    Geometry.parameters,ComputeKernel.surfaceBody,VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.fullSource,VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_kernel,VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.inputFormat,VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.weightFormat,VeriTile.Bench.Repairs.LoraExpandGemv.Pasted._bgmv_expand_unit_split_kernel,VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches.source,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]


theorem run_cons (A : Algebra α) (st : ComputeStmt) (rest : List ComputeStmt) (s : State α) :
    run A (st::rest) s=(step A st s).bind (run A rest) := by rw [run]; rfl

theorem active_run (A : Algebra α) (g : Geometry) (positive : 0<g.N) (s : State α) :
    run A (active (fullSource g.parameters)) s=run A (active (unitSplitSource g.parameters)) s := by
  rw [original_split,candidate_split,run_append,run_append]
  apply congrArg (fun f => (run A (before g) s).bind f)
  funext t
  rw [run_cons,run_cons,site_run A g positive]

theorem active_safe (A : Algebra α) (g : Geometry) (positive : 0<g.N)
    (bounds : RegionName → Nat) (s : State α) :
    Safety.traceSafeList A bounds (active (fullSource g.parameters)) s ↔
      Safety.traceSafeList A bounds (active (unitSplitSource g.parameters)) s := by
  rw [original_split,candidate_split,Safety.traceSafeList_append,Safety.traceSafeList_append]
  apply and_congr_right
  intro _
  apply forall_congr'
  intro t
  apply imp_congr_right
  intro _
  rw [Safety.traceSafeList_cons,Safety.traceSafeList_cons,site_run A g positive,
    site_safe A g bounds t]

theorem kernel_run (A : Algebra α) (g : Geometry) (positive : 0<g.N) (s : State α) :
    exec A (fullSource g.parameters) s=exec A (unitSplitSource g.parameters) s := by
  change run A (fullSource g.parameters).surfaceBody s=run A (unitSplitSource g.parameters).surfaceBody s
  rw [original_code,candidate_code,run_append,run_append]
  apply congrArg (fun f => (run A (header g) s).bind f)
  funext t
  simp only [run_cons,step,active_run A g positive]

theorem kernel_safe (A : Algebra α) (g : Geometry) (positive : 0<g.N)
    (bounds : RegionName → Nat) (s : State α) :
    TraceSafe A bounds (fullSource g.parameters) s ↔ TraceSafe A bounds (unitSplitSource g.parameters) s := by
  unfold TraceSafe
  rw [original_code,candidate_code,Safety.traceSafeList_append,Safety.traceSafeList_append]
  apply and_congr_right
  intro _
  apply forall_congr'
  intro t
  apply imp_congr_right
  intro _
  simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,and_true]
  simp [Safety.stepSafe_unfold,active_safe A g positive bounds]


#axiomsClean kernel_run
#axiomsClean kernel_safe
end
end VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.ActualPair
