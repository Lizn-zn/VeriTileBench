import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalGrid
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 7000000
set_option maxRecDepth 30000

theorem local_safe (rd : Rounding) (plans : Plans) (g : GlobalCall) (cand : Bool) (hp : 0<g.config.block)
    (pid : Nat) (active : pid*g.config.block<g.config.size) (s : State Ext) (bounded : boundedInput s g.config.size)
    (bounds : RegionName→Nat) (input : ∀ i<g.config.size,i<bounds BoundSource.X)
    (hV : pid<bounds BoundSource.V) (hI : pid<bounds (Region.cast BoundSource.I)) :
    (firstJob rd plans g cand pid).Safe bounds s := by
  let init:=initialAt s pid
  have valid : boundedInput init g.config.size:=bounded
  have safe := first_safe rd plans g init hp (by simpa [init,initialAt] using active) valid bounds input (by simpa [init,initialAt] using hV) (by simpa [init,initialAt] using hI)
  unfold firstJob Invocation.Safe
  rw [JITIO.firstLaunch_initial,JITIO.atProgram_initial]
  change TraceSafe (GModel rd plans) bounds (kern g cand) (JITStage1.arguments init g.config.size 0)
  cases cand
  · exact safe
  · exact ((same_first g _ _).2 bounds).mp safe

theorem grid_safe (rd : Rounding) (plans : Plans) (g : GlobalCall) (cand : Bool) (hp : 0<g.config.block)
    (work : List Nat) (valid : ∀ pid∈work,pid*g.config.block<g.config.size) (s before : State Ext)
    (bounded : boundedInput before g.config.size) (same : s.mem BoundSource.X=before.mem BoundSource.X)
    (bounds : RegionName→Nat) (input : ∀ i<g.config.size,i<bounds BoundSource.X)
    (values : ∀ i∈work,i<bounds BoundSource.V) (indices : ∀ i∈work,i<bounds (Region.cast BoundSource.I)) :
    ScheduleSafe bounds (work.map (firstJob rd plans g cand)) s := by
  induction work generalizing s with
  | nil=>trivial
  | cons pid rest ih=>
    constructor
    · exact local_safe rd plans g cand hp pid (valid pid (by simp)) s (by simpa [boundedInput,same] using bounded) bounds input (values pid (by simp)) (indices pid (by simp))
    · intro t ran
      obtain ⟨next,rr,stable,_,_⟩:=local_execution rd plans g cand hp pid (valid pid (by simp)) s before bounded same
      have eq : t=next := Option.some.inj (ran.symm.trans rr)
      subst t
      exact ih (fun j hj=>valid j (by simp [hj])) next stable (fun j hj=>values j (by simp [hj])) (fun j hj=>indices j (by simp [hj]))
#axiomsClean grid_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
