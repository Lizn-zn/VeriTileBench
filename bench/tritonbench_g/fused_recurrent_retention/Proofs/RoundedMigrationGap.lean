import bench.tritonbench_g.fused_recurrent_retention.FPEquiv
import bench.tritonbench_g.fused_recurrent_retention.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.FusedRecurrentRetention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Quoted
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private abbrev model (r : Rounding) (plans : RoundedExt.Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
private def source (v : Bool) (mode : Mode) (s : Shape) (incoming finalGradient : Fin 4 → Nat)
    (seed final : Bool) : ComputeKernel :=
  if v then Pair.kernel Bool.true mode (KernelInterface.layout s incoming finalGradient) seed final
  else Quoted.kernel mode s (KernelInterface.buffers s incoming finalGradient) seed final

/-- The existing Legacy source rewrite actually preserves real rounded execution
on every state, not just the old tagged compiler graph. -/
theorem same_source (M : Algebra Ext) (mode : Mode) (s : Shape) (incoming finalGradient : Fin 4 → Nat)
    (seed final : Bool) (u : State Ext) :
    exec M (source Bool.false mode s incoming finalGradient seed final) u=
      exec M (source Bool.true mode s incoming finalGradient seed final) u ∧
    ∀ bounds,TraceSafe M bounds (source Bool.false mode s incoming finalGradient seed final) u ↔
      TraceSafe M bounds (source Bool.true mode s incoming finalGradient seed final) u := by
  cases mode
  · exact ⟨(Pair.kernel_run M .forward (KernelInterface.layout s incoming finalGradient) seed final u).symm,
      fun bounds => (Pair.kernel_safe M .forward (KernelInterface.layout s incoming finalGradient) seed final bounds u).symm⟩
  · exact ⟨(Pair.kernel_run M .backward (KernelInterface.layout s incoming finalGradient) seed final u).symm,
      fun bounds => (Pair.kernel_safe M .backward (KernelInterface.layout s incoming finalGradient) seed final bounds u).symm⟩

theorem no_strong_refutation (mode : Mode) (s : Shape) (incoming finalGradient : Fin 4 → Nat)
    (seed final : Bool) (scale : Ext) :
    ¬ ((original mode s incoming finalGradient seed final scale).pair
      (candidate mode s incoming finalGradient seed final scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨ps,perm,eq⟩:=(serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(source Bool.true mode s incoming finalGradient seed final,p)
  have hy : Serialization ((candidate mode s incoming finalGradient seed final scale).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) u=runSchedule (runs ys r plans) u := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on (source Bool.false mode s incoming finalGradient seed final) (model r plans))
      (fun p:LaunchProgram=>p.on (source Bool.true mode s incoming finalGradient seed final) (model r plans))
      (fun p t=>(same_source _ mode s incoming finalGradient seed final ((p.on (source Bool.false mode s incoming finalGradient seed final) (model r plans)).initial t)).1)
      (fun p t b=>(same_source _ mode s incoming finalGradient seed final ((p.on (source Bool.false mode s incoming finalGradient seed final) (model r plans)).initial t)).2 b)
      ps u).1
  rw [ar,br] at same
  cases same
  exact ne rfl

/-- The actual rounded reduction domain has valid plans with explicit zero
padding, which no legacy product/FMA dot plan can preserve leaf-for-leaf.
This is a structural migration gap, not a numerical counterexample. -/
theorem padded_sum_no_legacy_plan (n : Nat) :
    ¬ ∃ p : FusedRecurrentRetention.DotPlan,
       (p.leaves.map some).Perm
        ((FP.Equational.ReductionPlan.withSeed n).tree.leaves.map (Option.map Fin.val)) := by
  rintro ⟨p,h⟩
  have padding : none ∈ ((FP.Equational.ReductionPlan.withSeed n).tree.leaves.map (Option.map Fin.val)) := by
    simp [FP.Equational.ReductionPlan.withSeed,FP.Equational.ReductionTree.ofList_leaves]
  have impossible := h.symm.subset padding
  simp at impossible


/-- The actual forward body includes an explicit FP32 sum, rather than the
legacy staged product-plan operation. -/
theorem actual_forward_sum (p : Layout) (seed final : Bool) :
    ∃ n : Nat, (Quoted.Program.forwardParts p forwardRegions seed final).body[n]? =
      some (ComputeStmt.assign .real [p.BV] "_o" (.compute (.alg .fp32
        (.reduceSum ⟨1,by simp⟩ Bool.false (.ref .real [p.BV,p.BK] "_o"))))) := by
  first
  | exact ⟨5,rfl⟩
  | exact ⟨6,rfl⟩
  | exact ⟨7,rfl⟩
  | exact ⟨8,rfl⟩
  | exact ⟨9,rfl⟩
  | exact ⟨10,rfl⟩
  | exact ⟨11,rfl⟩
  | exact ⟨12,rfl⟩

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean padded_sum_no_legacy_plan
#axiomsClean actual_forward_sum
end
end VeriTile.Bench.Repairs.FusedRecurrentRetention.RoundedFP
