import bench.tritonbench_g.context_attn_fwd.FPEquiv
import bench.tritonbench_g.context_attn_fwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.ContextAttnFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnFwd
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 30000

theorem same_source (M : Algebra Ext) (p : Layout) (regions : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) (s : State Ext) :
    exec M (kernel p regions .fp32 scale) s=exec M (blockEndFactoredFP32 p regions scale) s ∧
    ∀ bounds,TraceSafe M bounds (kernel p regions .fp32 scale) s ↔
      TraceSafe M bounds (blockEndFactoredFP32 p regions scale) s :=
  ⟨SourcePair.same_run M p regions scale s,fun b=>SourcePair.same_safe M b p regions scale s⟩

theorem no_strong_refutation (p : Layout) (regions : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) :
    ¬ ((original p regions extent g scale).pair (candidate p regions extent g scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=kernel p regions .fp32 scale
  let right:=blockEndFactoredFP32 p regions scale
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate p regions extent g scale).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
      (fun j t=>(same_source _ p regions extent g scale ((j.on left (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun j t b=>(same_source _ p regions extent g scale ((j.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

theorem input_channel_dtype (p : Layout) (regions : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) (i : Fin (IO.FP.io p regions extent g scale).inputs.length)
    (hi : i.val < 3) : (IO.FP.io p regions extent g scale).inputs[i].dtype=.fp32 := by
  unfold IO.FP.io ofAlgorithmAt ofAlgorithm
  rw [Algorithm.get_ofFn]
  simp [Algorithm.input,Algorithm.dtype,RealInterface.io,RealInterface.inputType,floatDType,hi]

theorem public_input_reads_default (p : Layout) (regions : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) (vals : (IO.FP.io p regions extent g scale).Inputs)
    (s : State Ext) (cells : (IO.FP.io p regions extent g scale).InputCells vals s)
    (i : Fin (IO.FP.io p regions extent g scale).inputs.length) (hi : i.val < 3)
    (j : TileIndex ((IO.FP.io p regions extent g scale).inputs[i]).shape) (active : (IO.FP.io p regions extent g scale).inputMask i vals j) :
    (s.mem (IO.FP.io p regions extent g scale).inputs[i].buf ((IO.FP.io p regions extent g scale).read i vals j)).read .real = defaultValue .real := by
  rw [cells i j active]
  simp only [Cell.read]
  split
  · rename_i hh
    have e:=input_channel_dtype p regions extent g scale i hi
    rw [hh] at e
    contradiction
  · rfl

theorem actual_load_uses_real_cells (M : Algebra Ext) {shape : TileShape}
    (mem : MemAccess .real shape) (mask : MaskOpt .real shape) (s : State Ext) :
    evalComputeOp M (.load .fp32 mem mask) s = (do
      let v ← evalOp M (some .fp32) (.load .real mem mask) s
      return fun i=>M.fp32Load (v i)) := rfl

theorem source_query_load (p : Layout) (regions : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) :
    ∃ i : Nat, ∃ name : RegName, ∃ mem : MemAccess .real [p.BM,p.D], ∃ mask : MaskOpt .real [p.BM,p.D],
      (kernel p regions .fp32 scale).surfaceBody[i]? = some (.assign .real [p.BM,p.D] name (.compute (.load .fp32 mem mask))) := by
  exact ⟨13,_,_,_,rfl⟩

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean input_channel_dtype
#axiomsClean public_input_reads_default
#axiomsClean actual_load_uses_real_cells
#axiomsClean source_query_load
end
end VeriTile.Bench.Repairs.ContextAttnFwd.RoundedFP
