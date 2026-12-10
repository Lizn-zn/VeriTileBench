import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalFloatingStore
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

def valueCell (rd : Rounding) {casts kind} (binding : BoundSource.Binding casts kind) (x : Ext) : Cell Ext :=
  match binding with
  | .floating k _ _ => floatCell rd k x
  | .integer k _ => match clamp rd k.lower k.upper x with
    | .fin z => intCell k z
    | _ => intCell k 0

def firstWritten (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (hp : 0<g.config.block) : State Ext :=
  (s.write BoundSource.V (s.pids 0) (valueCell rd g.binding (loadedValue rd plans s BoundSource.X g.config.size g.config.block 0 hp))).write
    (Region.cast BoundSource.I) (s.pids 0) (.mk .int (Int.ofNat (firstIndex rd plans s BoundSource.X g.config.size g.config.block 0 hp)))

def boundedInput (s : State Ext) (size : Nat) : Prop := ∀ i<size,∃ x : ℝ,(s.mem BoundSource.X i).read .real=.fin x ∧ |x|≤32768

theorem first_run (rd : Rounding) (plans : Plans) (g : GlobalCall) (s : State Ext) (hp : 0<g.config.block)
    (active : s.pids 0*g.config.block<g.config.size) (bounded : boundedInput s g.config.size) :
    ∃ t,exec (GModel rd plans) (JITBinding.first g.binding g.config g.index64) (JITStage1.arguments s g.config.size 0)=some t ∧
      t.mem=(firstWritten rd plans g s hp).mem := by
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
  have ran : ∃ u,run (GModel rd plans) ((JITBinding.first binding c wide).surfaceBody.drop 17) t=some u ∧
      u.mem=(firstWritten rd plans ⟨casts,kind,binding,c,wide⟩ s hp).mem := by
    cases binding with
    | floating k round codec =>
      obtain ⟨u,ru,mu⟩:=floatTail_run rd plans k BoundSource.X BoundSource.V BoundSource.I c.block wide t (s.pids 0+0) (s.pids 0+0)
        (firstIndex rd plans s BoundSource.X c.size c.block 0 hp) (loadedValue rd plans s BoundSource.X c.size c.block 0 hp) ready.mid ready.idx ready.winner ready.selected
      refine ⟨u,ru,?_⟩
      rw [mu]
      simp [firstWritten,valueCell,State.write,ready.memory]
    | integer k zero =>
      obtain ⟨z,hz,hs,hu⟩:=clamp_integer rd k y hyb
      obtain ⟨u,ru,mu⟩:=intTail_run rd plans k BoundSource.X BoundSource.V BoundSource.I c.block wide t (s.pids 0+0) (s.pids 0+0)
        (firstIndex rd plans s BoundSource.X c.size c.block 0 hp) y z ready.mid ready.idx ready.winner raw hz hs hu
      refine ⟨u,ru,?_⟩
      rw [mu]
      simp [firstWritten,valueCell,State.write,ready.memory,hy,hz]
  obtain ⟨u,ru,mu⟩:=ran
  refine ⟨u,?_,mu⟩
  change run (GModel rd plans) (JITBinding.first binding c wide).surfaceBody _=some u
  rw [←List.take_append_drop 17 (JITBinding.first binding c wide).surfaceBody,run_append]
  change (run (GModel rd plans) (globalPrefix dtype BoundSource.X BoundSource.V BoundSource.I c.block wide) _).bind _=some u
  rw [runPrefix]
  exact ru
#axiomsClean first_run
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
