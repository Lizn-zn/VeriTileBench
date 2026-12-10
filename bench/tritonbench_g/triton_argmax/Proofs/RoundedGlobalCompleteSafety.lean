import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalFirstSafety
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000

theorem first_safe (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (hp : 0<g.config.block)
    (active : s.pids 0*g.config.block<g.config.size) (bounded : boundedInput s g.config.size)
    (bounds : RegionName→Nat) (input : ∀ i<g.config.size,i<bounds BoundSource.X)
    (hV : s.pids 0<bounds BoundSource.V) (hI : s.pids 0<bounds (Region.cast BoundSource.I)) :
  TraceSafe (GModel rd plans) bounds (JITBinding.first g.binding g.config g.index64) (JITStage1.arguments s g.config.size 0) := by
  rcases g with ⟨casts,kind,binding,c,wide⟩
  let dtype:=JITBinding.dtype binding
  obtain ⟨t,runPrefix,ready⟩ := prefix_run rd plans s dtype BoundSource.X BoundSource.V BoundSource.I c.size c.block 0 wide hp
  have all : ∀ i<c.size,∃ x,(GModel rd plans).fp32Load ((s.mem BoundSource.X i).read .real)=.fin x := by
    intro i hi
    obtain ⟨x,hx,hb⟩:=bounded i hi
    rw [hx]
    obtain ⟨y,hy,_⟩:=load_small rd plans x hb
    exact ⟨y,hy⟩
  have valid := loaded_valid rd plans s BoundSource.X c.size c.block 0 hp (by simpa using active) all
  obtain ⟨x,hx,hb⟩:=bounded _ valid
  have load : ∃ y,loadedValue rd plans s BoundSource.X c.size c.block 0 hp=.fin y ∧ |y|≤32769 := by
    unfold loadedValue
    rw [hx]
    exact load_small rd plans x hb
  obtain ⟨y,hy,hyb⟩:=load
  have raw : t.regs .real [] "max_val"=some (fun _=>Ext.fin y) := by rw [ready.raw,hy]
  change Safety.traceSafeList (GModel rd plans) bounds (JITBinding.first binding c wide).surfaceBody _
  rw [←List.take_append_drop 17 (JITBinding.first binding c wide).surfaceBody,Safety.traceSafeList_append]
  constructor
  · exact prefix_safe rd plans s dtype BoundSource.X BoundSource.V BoundSource.I c.size c.block 0 wide hp bounds input (input _ valid)
  · intro next ran
    have eq : next=t := Option.some.inj (ran.symm.trans runPrefix)
    subst next
    cases binding with
    | floating k round codec =>
      exact floatTail_safe rd plans k BoundSource.X BoundSource.V BoundSource.I c.block wide t (s.pids 0+0) (s.pids 0+0)
        (firstIndex rd plans s BoundSource.X c.size c.block 0 hp) (loadedValue rd plans s BoundSource.X c.size c.block 0 hp) bounds ready.mid ready.idx ready.winner ready.selected (by simpa using hV) (by simpa using hI)
    | integer k zero =>
      obtain ⟨z,hz,hs,hu⟩:=clamp_integer rd k y hyb
      exact intTail_safe rd plans k BoundSource.X BoundSource.V BoundSource.I c.block wide t (s.pids 0+0) (s.pids 0+0)
        (firstIndex rd plans s BoundSource.X c.size c.block 0 hp) y z bounds ready.mid ready.idx ready.winner raw hz hs hu (by simpa using hV) (by simpa using hI)
#axiomsClean first_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
