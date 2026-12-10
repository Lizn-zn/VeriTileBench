import bench.tritonbench_g.chunk_gated_attention.Proofs.RoundedInnerPair
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ChunkGatedAttention
open VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.SourcePair
open VeriTile.Bench.TritonBenchG.ChunkGatedAttention
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 25000

def stageSource (cand : Bool) (s : Stage) (base : Nat) :=
  match s with | .inner c=>innerSource cand c base | .cumulative c=>cumulativeSource cand c base

def plansOf (s : Stage) : List LaunchPlan.Item :=
  match s with | .inner c=>c.plans | .cumulative c=>c.plans

theorem matching_source (r : Rounding) (p : Plans) (s : Stage) (base : Nat) (u : State Ext) :
    FP.Structural.exec (model r p) (stageSource Bool.false s base) u=
      FP.Structural.exec (model r p) (stageSource Bool.true s base) u ∧
    ∀ b,TraceSafe (model r p) b (stageSource Bool.false s base) u ↔
      TraceSafe (model r p) b (stageSource Bool.true s base) u := by
  cases s with
  | inner c=>exact inner_pair r p c base u
  | cumulative c=>exact cumulative_pair (model r p) c base u

theorem matching_serialization (r : Rounding) (p : Plans) (s : Stage) (work : List LaunchPlan.Item)
    (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization (work.map (planLaunch (stageSource Bool.false s))) xs) :
    ∃ ys, Serialization (work.map (planLaunch (stageSource Bool.true s))) ys ∧
      ∀ u,runSchedule (runs xs r p) u=runSchedule (runs ys r p) u ∧
        ∀ b,ScheduleSafe b (runs xs r p) u ↔ ScheduleSafe b (runs ys r p) u := by
  induction work generalizing xs with
  | nil=>
    have e:xs=[] := (serialization_nil_iff _).mp hx
    subst xs
    exact ⟨[],Serialization.nil,fun u=>⟨rfl,fun _=>Iff.rfl⟩⟩
  | cons plan work ih=>
    obtain ⟨ps,xt,hperm,ht,he⟩ := (serialization_cons_iff _ _ _).mp hx
    obtain ⟨yt,hyt,eqt⟩:=ih xt ht
    let a:=stageSource Bool.false s plan.base
    let z:=stageSource Bool.true s plan.base
    let ys:=ps.map (fun g=>(z,g))++yt
    have le : xs=ps.map (fun g=>(a,g))++xt := he
    have hy : Serialization ((plan::work).map (planLaunch (stageSource Bool.true s))) ys := by
      apply (serialization_cons_iff _ _ _).mpr
      exact ⟨ps,yt,hperm,hyt,rfl⟩
    refine ⟨ys,hy,?_⟩
    intro u
    have preResult := schedule_congruence (fun g:LaunchProgram=>g.on a (model r p))
      (fun g:LaunchProgram=>g.on z (model r p))
      (fun g t=>(matching_source r p s plan.base ((g.on a (model r p)).initial t)).1)
      (fun g t b=>(matching_source r p s plan.base ((g.on a (model r p)).initial t)).2 b) ps u
    simp only [model,RoundedKernelPair.backend] at preResult
    rw [le,runs_eq_runsOn,runs_eq_runsOn]
    simp only [ys,runsOn,List.map_append,List.map_map,Function.comp_def]
    constructor
    · rw [runSchedule_append,runSchedule_append,preResult.1]
      congr 1
      funext v
      exact (eqt v).1
    · intro b
      rw [scheduleSafe_append,scheduleSafe_append,preResult.2 b,preResult.1]
      exact and_congr Iff.rfl (forall_congr' fun v=>imp_congr_right fun _=>(eqt v).2 b)

theorem no_strong_refutation (s : Stage) : ¬ ((original s).pair (candidate s)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,p,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  have hx : Serialization ((plansOf s).map (planLaunch (stageSource Bool.false s))) xs := by cases s <;> exact hxs
  obtain ⟨ys,hy,eq⟩:=matching_serialization r p s (plansOf s) xs hx
  have hys : Serialization ((candidate s).launches vals) ys := by cases s <;> exact hy
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest ys hys
  have equal := (eq u).1
  rw [ar,br] at equal
  cases equal
  exact ne rfl
#axiomsClean matching_serialization
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
