import bench.tritonbench_g.block_sparse_attn.FPEquiv
import bench.tritonbench_g.block_sparse_attn.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem same_source (M : Algebra Ext) (p : Parameters) (s : State Ext) :
  exec M (source p) s = exec M (quotientRemainder p) s ∧
  ∀ bounds, TraceSafe M bounds (source p) s ↔ TraceSafe M bounds (quotientRemainder p) s :=
  ⟨(PairConnection.source_pair M p).run s,fun b=>(PairConnection.source_pair M p).safe b s⟩

theorem no_strong_refutation (p : Parameters) (batches visits : Nat) :
    ¬ ((original p batches visits).pair (candidate p batches visits)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=source p
  let right:=quotientRemainder p
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate p batches visits).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
      (fun j t=>(same_source _ p ((j.on left (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun j t b=>(same_source _ p ((j.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

/-- The Legacy backend cannot directly represent arbitrary rounded reduction
shapes: for a non-16 line, even nonempty, it returns a constant zero. -/
theorem legacy_reduction_outside_16 (a : Arithmetic Ext) (x : Fin 1 → Replicas Ext) :
    reduceLine a a.add x = broadcast a.zero := by
  simp [reduceLine]

/-- The Legacy cast port ignores both source and target formats. -/
theorem legacy_cast_identity (a : Arithmetic Ext) (prec : Option ComputeDType)
    (d src : FloatDType) (v : Replicas Ext) : a.model.cast prec src d v=v := rfl

/-- The public and selected-Legacy invocation scale bindings are not the
same kind of value; the latter passes an arithmetic-specific port. -/
theorem legacy_argument (a : Arithmetic Ext) (p : Parameters) (id : PhysicalKernel.Program) :
  (PublicIO.invocation a Bool.true p id).arguments=[⟨"softmax_scale",.real,[],fun _=>broadcast (a.argument p.scale)⟩] := rfl

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean legacy_reduction_outside_16
#axiomsClean legacy_cast_identity
#axiomsClean legacy_argument
end
end VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.RoundedFP
