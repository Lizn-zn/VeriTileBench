import bench.tritonbench_g.context_attn_bloom.FPEquiv
import bench.tritonbench_g.context_attn_bloom.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.ContextAttnBloomWhole001.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnBloom Program
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 30000

theorem same_source (M : Algebra Ext) (g : Raw.Geometry) (regions : Regions) (s : State Ext) :
    exec M (kernel (Host.layout g.arguments) regions (Host.scale g.arguments)) s =
      exec M (IndexCSE.candidate (Host.layout g.arguments) regions (Host.scale g.arguments)) s ∧
    ∀ b,TraceSafe M b (kernel (Host.layout g.arguments) regions (Host.scale g.arguments)) s ↔
      TraceSafe M b (IndexCSE.candidate (Host.layout g.arguments) regions (Host.scale g.arguments)) s :=
  ⟨IndexCSE.execution M _ _ _ s, fun b=>IndexCSE.trace_safe M _ _ _ b s⟩

theorem no_strong_refutation (g : Raw.Geometry) (regions : Regions) (extent : RegionBounds) :
    ¬ ((original g regions extent).pair (candidate g regions extent)).Inequivalent := by
  classical
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=kernel (Host.layout g.arguments) regions (Host.scale g.arguments)
  let right:=IndexCSE.candidate (Host.layout g.arguments) regions (Host.scale g.arguments)
  let needed:=KernelIO.needed g regions extent (RealKernelIO.toValues regions extent
    (Algorithm.ctx (RealKernelIO.io g regions extent).toAlgorithmMemoryIO 1 floatDType vals 0))
  change Serialization (launches left g needed) xs at hxs
  by_cases hn : needed
  · simp only [launches,if_pos hn] at hxs
    obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
    let ys:=ps.map fun p=>(right,p)
    have hy : Serialization ((candidate g regions extent).launches vals) ys := by
      change Serialization (launches right g needed) ys
      simp only [launches,if_pos hn]
      exact (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
    obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
    have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
      rw [runs_eq_runsOn,runs_eq_runsOn,eq]
      simp only [ys,runsOn,List.map_map,Function.comp_def]
      exact (schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
        (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
        (fun p t=>(same_source _ g regions ((p.on left (RoundedKernelPair.backend r plans)).initial t)).1)
        (fun p t b=>(same_source _ g regions ((p.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
    rw [ar,br] at same
    cases same
    exact ne rfl
  · have ex : xs=[] := (serialization_nil_iff _).mp (by simpa only [launches,if_neg hn] using hxs)
    have hy : Serialization ((candidate g regions extent).launches vals) [] := by
      change Serialization (launches right g needed) []
      simp only [launches,if_neg hn]
      exact .nil
    obtain ⟨_,b,br,o,j,active,ne⟩:=rest [] hy
    subst xs
    change some s=some a at ar
    change some s=some b at br
    cases ar
    cases br
    exact ne rfl

theorem input_channel_dtype (g : Raw.Geometry) (regions : Regions) (extent : RegionBounds) (i : Fin (IO.FP.io g regions extent).inputs.length)
    (hi : i.val < 3) : (IO.FP.io g regions extent).inputs[i].dtype=.fp32 := by
  change Fin 8 at i
  fin_cases i <;> first | rfl | (simp at hi)

theorem public_input_reads_default (g : Raw.Geometry) (regions : Regions) (extent : RegionBounds) (vals : (IO.FP.io g regions extent).Inputs)
    (s : State Ext) (cells : (IO.FP.io g regions extent).InputCells vals s)
    (i : Fin (IO.FP.io g regions extent).inputs.length) (hi : i.val < 3)
    (j : TileIndex ((IO.FP.io g regions extent).inputs[i]).shape) (active : (IO.FP.io g regions extent).inputMask i vals j) :
    (s.mem (IO.FP.io g regions extent).inputs[i].buf ((IO.FP.io g regions extent).read i vals j)).read .real = defaultValue .real := by
  rw [cells i j active]
  simp only [Cell.read]
  split
  · rename_i hh
    have e:=input_channel_dtype g regions extent i hi
    rw [hh] at e
    contradiction
  · rfl

theorem actual_load_uses_real_cells (M : Algebra Ext) {shape : TileShape}
    (mem : MemAccess .real shape) (mask : MaskOpt .real shape) (s : State Ext) :
    evalComputeOp M (.load .fp32 mem mask) s = (do
      let v ← evalOp M (some .fp32) (.load .real mem mask) s
      return fun i=>M.fp32Load (v i)) := rfl

theorem source_query_load (g : Raw.Geometry) (regions : Regions) :
    ∃ i : Nat, ∃ shape : TileShape, ∃ name : RegName, ∃ mem : MemAccess .real shape, ∃ mask : MaskOpt .real shape,
      (kernel (Host.layout g.arguments) regions (Host.scale g.arguments)).surfaceBody[i]? =
        some (.assign .real shape name (.compute (.load .fp32 mem mask))) := by
  exact ⟨13,_,_,_,_,rfl⟩

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean input_channel_dtype
#axiomsClean public_input_reads_default
#axiomsClean actual_load_uses_real_cells
#axiomsClean source_query_load
end
end VeriTile.Bench.Repairs.ContextAttnBloomWhole001.RoundedFP
