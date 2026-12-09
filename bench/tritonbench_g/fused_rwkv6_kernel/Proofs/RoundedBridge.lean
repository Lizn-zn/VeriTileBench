import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.RoundedCompatibility
namespace VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt FusedRwkv6Kernel
open Source
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000

private theorem loop_compatible (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) (s : State Ext) :
    run (model r plans) [.forRange "_" 0 c.T 1 (parts c).body] s =
      run (engine (model r plans)) [.forRange "_" 0 c.T 1 (parts c).body] s ∧
    ∀ bounds,Safety.traceSafeList (model r plans) bounds [.forRange "_" 0 c.T 1 (parts c).body] s ↔
      Safety.traceSafeList (engine (model r plans)) bounds [.forRange "_" 0 c.T 1 (parts c).body] s := by
  have h := range_backend_congruence (model r plans) (engine (model r plans)) "_" 0 c.T 1 (parts c).body
    (fun t=>(body_compatible r plans c t).1) (fun b t=>(body_compatible r plans c t).2 b) s
  constructor
  · simp only [run,FP.Structural.step,h.1]
  · intro bounds
    simp only [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,FP.Structural.step,h.1,h.2 bounds]

theorem source_compatible (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) (s : State Ext) :
    exec (model r plans) (kernel c) s=exec (engine (model r plans)) (kernel c) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (kernel c) s ↔ TraceSafe (engine (model r plans)) bounds (kernel c) s := by
  change run _ (kernel c).surfaceBody s=run _ (kernel c).surfaceBody s ∧
    ∀ bounds,Safety.traceSafeList _ bounds (kernel c).surfaceBody s ↔
      Safety.traceSafeList _ bounds (kernel c).surfaceBody s
  rw [source_body,List.append_assoc]
  apply append_backend_congruence
  · exact fun t=>(entry_compatible r plans c t).1
  · intro t
    exact (append_backend_congruence _ _ _ _ (fun t=>(loop_compatible r plans c t).1)
      (fun t=>(finish_compatible r plans c t).1) (fun b t=>(loop_compatible r plans c t).2 b)
      (fun b t=>(finish_compatible r plans c t).2 b) t).1
  · exact fun b t=>(entry_compatible r plans c t).2 b
  · intro b t
    exact (append_backend_congruence _ _ _ _ (fun t=>(loop_compatible r plans c t).1)
      (fun t=>(finish_compatible r plans c t).1) (fun b t=>(loop_compatible r plans c t).2 b)
      (fun b t=>(finish_compatible r plans c t).2 b) t).2 b
#axiomsClean source_compatible
end
end VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
