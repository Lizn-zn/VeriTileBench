import bench.tritonbench_g.attn_fwd_triton.FPEquiv
import bench.tritonbench_g.attn_fwd_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.AttnFwdTritonTileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttnFwdTriton.TypedExecution ReadLocality
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
abbrev width (p : Config) := AttnFwdTriton.HostShape.blockD p.headDim

theorem same_source (M : Algebra Ext) (p : Config) (s : State Ext) :
    exec M (source p (width p) Bool.false) s=exec M (PairConnection.kernel p (width p)) s ∧
    ∀ bounds,TraceSafe M bounds (source p (width p) Bool.false) s ↔
      TraceSafe M bounds (PairConnection.kernel p (width p)) s :=
  ⟨(PairConnection.source_pair M p (width p)).run s,fun b=>(PairConnection.source_pair M p (width p)).safe b s⟩

theorem no_strong_refutation (p : Config) :
    ¬ ((original p).pair (candidate p)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=source p (width p) Bool.false
  let right:=PairConnection.kernel p (width p)
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate p).launches vals) ys :=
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

/-- The old recurrence's scalar update is an FMA node, not the public
backend's separately rounded multiplication/addition. -/
theorem legacy_contracts_product (prec mulPrec : Option ComputeDType)
    (d mulD : FloatDType) (a b c : Graph.Expr) :
    Graph.backend.binary prec d .add (.product mulPrec mulD Bool.false a b) c =
      .fma prec (Graph.nativeDType d) a b c := rfl

theorem legacy_same_native_cast (prec : Option ComputeDType) (x : Graph.Expr) :
  Graph.backend.cast prec .real .fp32 x=x := rfl

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean legacy_contracts_product
#axiomsClean legacy_same_native_cast
end
end VeriTile.Bench.Repairs.AttnFwdTritonTileChecked.RoundedFP
