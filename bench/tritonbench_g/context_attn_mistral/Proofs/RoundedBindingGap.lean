import bench.tritonbench_g.context_attn_mistral.FPEquiv
import bench.tritonbench_g.context_attn_mistral.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.ContextAttnMistralKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnMistral
open VeriTile.Bench.Repairs.ContextAttnMistral
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 30000

theorem same_source (M : Algebra Ext) (c : Host.Call) (capacity : RegionBounds) (s : State Ext) :
    exec M (KernelSource.original c.layout c.regions (Host.scale c.layout.D)) s=exec M (KernelSource.candidate c.layout c.regions (Host.scale c.layout.D)) s ∧
    ∀ bounds,TraceSafe M bounds (KernelSource.original c.layout c.regions (Host.scale c.layout.D)) s ↔
      TraceSafe M bounds (KernelSource.candidate c.layout c.regions (Host.scale c.layout.D)) s :=
  ⟨SourcePair.same_run M c.layout c.regions (Host.scale c.layout.D) s,fun b=>SourcePair.same_safe M b c.layout c.regions (Host.scale c.layout.D) s⟩

theorem no_strong_refutation (c : Host.Call) (capacity : RegionBounds) :
    ¬ ((original c capacity).pair (candidate c capacity)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=KernelSource.original c.layout c.regions (Host.scale c.layout.D)
  let right:=KernelSource.candidate c.layout c.regions (Host.scale c.layout.D)
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate c capacity).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
      (fun p t=>(same_source _ c capacity ((p.on left (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun p t b=>(same_source _ c capacity ((p.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

theorem input_channel_dtype (c : Host.Call) (capacity : RegionBounds) (i : Fin (IO.FP.io c capacity).inputs.length)
    (hi : i.val < 3) : (IO.FP.io c capacity).inputs[i].dtype=.fp32 := by
  unfold IO.FP.io ofAlgorithmAt ofAlgorithm
  rw [Algorithm.get_ofFn]
  simp [Algorithm.input,Algorithm.dtype,RealInterface.programIO,RealInterface.inputType,floatDType,hi]

theorem public_input_reads_default (c : Host.Call) (capacity : RegionBounds) (vals : (IO.FP.io c capacity).Inputs)
    (s : State Ext) (cells : (IO.FP.io c capacity).InputCells vals s)
    (i : Fin (IO.FP.io c capacity).inputs.length) (hi : i.val < 3)
    (j : TileIndex ((IO.FP.io c capacity).inputs[i]).shape) (active : (IO.FP.io c capacity).inputMask i vals j) :
    (s.mem (IO.FP.io c capacity).inputs[i].buf ((IO.FP.io c capacity).read i vals j)).read .real = defaultValue .real := by
  rw [cells i j active]
  simp only [Cell.read]
  split
  · rename_i hh
    have e:=input_channel_dtype c capacity i hi
    rw [hh] at e
    contradiction
  · rfl

theorem actual_load_uses_real_cells (M : Algebra Ext) {shape : TileShape}
    (mem : MemAccess .real shape) (mask : MaskOpt .real shape) (s : State Ext) :
    evalComputeOp M (.load .fp32 mem mask) s = (do
      let v ← evalOp M (some .fp32) (.load .real mem mask) s
      return fun i=>M.fp32Load (v i)) := rfl

theorem source_query_load (c : Host.Call) (capacity : RegionBounds) :
    ∃ i : Nat, ∃ name : RegName, ∃ mem : MemAccess .real [c.layout.BM,c.layout.D], ∃ mask : MaskOpt .real [c.layout.BM,c.layout.D],
      (KernelSource.original c.layout c.regions (Host.scale c.layout.D)).surfaceBody[i]? = some (.assign .real [c.layout.BM,c.layout.D] name (.compute (.load .fp32 mem mask))) := by
  exact ⟨13,_,_,_,rfl⟩

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean input_channel_dtype
#axiomsClean public_input_reads_default
#axiomsClean actual_load_uses_real_cells
#axiomsClean source_query_load
end
end VeriTile.Bench.Repairs.ContextAttnMistralKernel.RoundedFP
