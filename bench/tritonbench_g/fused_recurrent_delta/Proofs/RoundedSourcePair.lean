import bench.tritonbench_g.fused_recurrent_delta.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.FusedRecurrentDelta.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelProgram
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000

def prog (kind : KernelProgram.Kind) (s : Shape) (f : Flags) (scale : ℝ) (bh iv : Nat) : LaunchProgram :=
  let inv:=RuntimeIO.invocation Exact.back kind Bool.false s f scale bh iv
  programOf inv inv.arguments

theorem real_invocation (kind : KernelProgram.Kind) (s : Shape) (f : Flags) (scale : ℝ) (bh iv : Nat)
    (r : Rounding) (plans : Plans) (u : State Ext) :
    let g:=prog kind s f scale bh iv
    let M:=RoundedKernelPair.backend r plans
    (g.on (RuntimeIO.source kind Bool.false s f) M).run u=
      (g.on (RuntimeIO.source kind Bool.true s f) M).run u ∧
    ∀ bounds,(g.on (RuntimeIO.source kind Bool.false s f) M).Safe bounds u ↔
      (g.on (RuntimeIO.source kind Bool.true s f) M).Safe bounds u := by
  dsimp only
  let g:=prog kind s f scale bh iv
  let M:=RoundedKernelPair.backend r plans
  let i := (g.on (RuntimeIO.source kind Bool.false s f) M).initial u
  have pid : i.pids 1=0 := by
    simp [i,g,prog,programOf,LaunchProgram.on,RuntimeIO.invocation,Interface.job,Invocation.initial,bindRegisters,State.setReg]
  exact ⟨SourcePair.executes M kind s f i pid,fun b=>SourcePair.safe M kind s f i pid b⟩

theorem no_strong_refutation (kind : KernelProgram.Kind) (s : Shape) (f : Flags) (scale : ℝ) (bh iv : Nat) :
    ¬ ((original kind s f scale bh iv).pair (candidate kind s f scale bh iv)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let g:=prog kind s f scale bh iv
  let a:=RuntimeIO.source kind Bool.false s f
  let z:=RuntimeIO.source kind Bool.true s f
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have ly : Serialization ((candidate kind s f scale bh iv).launches vals) [(z,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ ly
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,g)] r plans) u := by
    rw [lx,runs_eq_runsOn,runs_eq_runsOn]
    change ((g.on a (RoundedKernelPair.backend r plans)).run u).bind some =
      ((g.on z (RoundedKernelPair.backend r plans)).run u).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (real_invocation kind s f scale bh iv r plans u).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean real_invocation
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.FusedRecurrentDelta.RoundedFP
