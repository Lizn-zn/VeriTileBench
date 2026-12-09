import bench.tritonbench_g.fused_activation.FPEquiv
import bench.tritonbench_g.fused_activation.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation

namespace VeriTile.Bench.Repairs.FusedActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Rewrite (commutedCell commutedScalar commutedExecution commuted_memory commutedMemory)
open VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs (offset)
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
private theorem add_comm_actual (r : Rounding) (plans : Plans) (x y : Ext) :
    (model r plans).binary (some .fp32) .real .add x y = (model r plans).binary (some .fp32) .real .add y x := by
  change r.apply none (some .fp32) .real (x.add y)=r.apply none (some .fp32) .real (y.add x)
  have eq : x.add y=y.add x := by cases x <;> cases y <;> simp [Ext.add,add_comm]
  rw [eq]

private theorem cell_equal (r : Rounding) (plans : Plans) (p : Parameters) (W : Nat) (m : ℝ) (a : Bool)
    (mem : RegionName→Nat→Cell Ext) (off : Nat) :
    resultCell (model r plans) p W m a mem off=commutedCell (model r plans) p W m a mem off := by
  unfold resultCell commutedCell scalar commutedScalar
  rw [add_comm_actual r plans _ ((model r plans).fp32Load ((mem p.y (off%W)).read .real))]

private def actualKernel (v : Bool) (W N B : Nat) (a : Bool) : ComputeKernel :=
  if v then fused_add_mul_activation_commuted_kernel "x" "bias" "input" W N B (1/2) a
  else candidateKernel (parameters N B) W (1/2) a
private def inv (r : Rounding) (plans : Plans) (v : Bool) (W N B : Nat) (a : Bool) (pid : Nat) : Invocation Ext :=
  ({pids:=axis0 pid} : LaunchProgram).on (actualKernel v W N B a) (model r plans)

/-- Actual rounded source executions agree on raw memory in a fixed CTA order,
without the legacy finite-domain rewrite assumption. -/
theorem matching_step (r : Rounding) (plans : Plans) (W N B : Nat) (a : Bool) (pid : Nat) (s t : State Ext)
    (hm : s.mem=t.mem) : ∃ u v,(inv r plans Bool.false W N B a pid).run s=some u ∧
      (inv r plans Bool.true W N B a pid).run t=some v ∧ u.mem=v.mem := by
  let x:=(inv r plans Bool.false W N B a pid).initial s
  let y:=(inv r plans Bool.true W N B a pid).initial t
  let p:=parameters N B
  refine ⟨(execution (model r plans) p W (1/2) a x).val,(commutedExecution (model r plans) p W (1/2) a y).val,
    (execution (model r plans) p W (1/2) a x).property,(commutedExecution (model r plans) p W (1/2) a y).property,?_⟩
  rw [execution_memory,commuted_memory]
  unfold expectedMemory commutedMemory
  have mem : x.mem=y.mem := hm
  have pid_eq : x.pids=y.pids := rfl
  simp only [active,offset,mem,pid_eq,cell_equal r plans p W (1/2) a]

private theorem same_order (r : Rounding) (plans : Plans) (W N B : Nat) (a : Bool) (ids : List Nat)
    (s t : State Ext) (hm : s.mem=t.mem) : ∃ u v,
    runSchedule (ids.map (inv r plans Bool.false W N B a)) s=some u ∧
    runSchedule (ids.map (inv r plans Bool.true W N B a)) t=some v ∧ u.mem=v.mem := by
  induction ids generalizing s t with
  | nil=>exact ⟨s,t,rfl,rfl,hm⟩
  | cons pid ids ih=>
    obtain ⟨s',t',hs,ht,mem⟩:=matching_step r plans W N B a pid s t hm
    obtain ⟨u,v,hu,hv,eq⟩:=ih s' t' mem
    exact ⟨u,v,by simp only [List.map_cons,runSchedule,hs,Option.bind_some,hu],
      by simp only [List.map_cons,runSchedule,ht,Option.bind_some,hv],eq⟩

private theorem serial (v : Bool) (W N B : Nat) (a : Bool) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.grid (actualKernel v W N B a) ((N+B-1)/B)] xs) :
    ∃ ids : List Nat,ids.Perm (List.range ((N+B-1)/B)) ∧
      xs=ids.map (fun pid=>(actualKernel v W N B a,({pids:=axis0 pid}:LaunchProgram))) := by
  apply serialization_mapped (actualKernel v W N B a) (List.range ((N+B-1)/B))
    (fun pid=>{pids:=axis0 pid}) (fun p=>p.pids 0) (fun _=>rfl)
  exact h

theorem no_strong_refutation (W N B : Nat) (a : Bool) :
    ¬ ((original W N B a).pair (candidate W N B a)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,u,ar,rest⟩:=h
  obtain ⟨ids,perm,le⟩:=serial Bool.false W N B a xs hxs
  let ys:=ids.map (fun pid=>(actualKernel Bool.true W N B a,({pids:=axis0 pid}:LaunchProgram)))
  have hy : Serialization ((candidate W N B a).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map (fun pid=>({pids:=axis0 pid}:LaunchProgram)),perm.map _,?_⟩
    simp [ys,KernelLaunch.grid,List.map_map,Function.comp_def,actualKernel]
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest ys hy
  obtain ⟨u',v',ur,vr,mem⟩:=same_order r plans W N B a ids s s rfl
  have l : runs xs r plans=ids.map (inv r plans Bool.false W N B a) := by
    rw [runs_eq_runsOn,le]
    simp [runsOn,List.map_map,Function.comp_def,inv]
  have rr : runs ys r plans=ids.map (inv r plans Bool.true W N B a) := by
    rw [runs_eq_runsOn]
    simp [ys,runsOn,List.map_map,Function.comp_def,inv]
  have eu : u=u' := Option.some.inj (ar.symm.trans (l ▸ ur))
  have ev : v=v' := Option.some.inj (br.symm.trans (rr ▸ vr))
  subst u v
  apply ne
  unfold outputCell
  rw [mem]

#axiomsClean matching_step
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.FusedActivation.RoundedFP
