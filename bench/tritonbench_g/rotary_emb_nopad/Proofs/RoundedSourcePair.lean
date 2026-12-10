import bench.tritonbench_g.rotary_emb_nopad.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelInterface
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000

theorem actual_pair (M : Algebra Ext) (cached : Bool) (g : Geometry) (s : State Ext) :
    FP.Structural.exec M (sourceOf cached Bool.false g) s=
      FP.Structural.exec M (sourceOf cached Bool.true g) s ∧
      ∀ b,TraceSafe M b (sourceOf cached Bool.false g) s ↔ TraceSafe M b (sourceOf cached Bool.true g) s := by
  cases cached
  · exact ⟨AddressCSE.uncached_execution M _ s,fun b=>AddressCSE.uncached_safe M _ b s⟩
  · exact ⟨AddressCSE.cached_execution M _ s,fun b=>AddressCSE.cached_safe M _ b s⟩

theorem no_strong_refutation (cached : Bool) (g : Geometry) (pid0 pid1 : Nat) :
    ¬ ((original cached g pid0 pid1).pair (candidate cached g pid0 pid1)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a:=sourceOf cached Bool.false g
  let z:=sourceOf cached Bool.true g
  let inv:=job a pid0 pid1
  let prog:=programOf inv
  have lx : xs=[(a,prog)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have ly : Serialization ((candidate cached g pid0 pid1).launches vals) [(z,prog)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ ly
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,prog)] r plans) u := by
    rw [lx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a ((prog.on a (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) z ((prog.on a (RoundedKernelPair.backend r plans)).initial u)).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (actual_pair (RoundedKernelPair.backend r plans) cached g _).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean actual_pair
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP
