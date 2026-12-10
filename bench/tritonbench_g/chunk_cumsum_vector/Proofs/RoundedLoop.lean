import bench.tritonbench_g.chunk_cumsum_vector.Proofs.RoundedAccess
namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural RoundedExt IndexProgram FPProgram FPValues
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

structure Ready (M : Algebra Ext) (h : Call) (c : Config) (p : Geometry.Program h) (s : State Ext) : Prop where
  batch : s.regs .int [] "i_b"=some (fun _=>(p.row/h.H:Int))
  head : s.regs .int [] "i_h"=some (fun _=>(p.row%h.H:Int))
  mask : s.regs .bool [BS] "active_s"=some (axisMask h.S BS (p.feature*BS))
  columns : s.regs .int [BS] "columns"=some (coordinate h.S BS (p.feature*BS))
  triangular : s.regs .real [c.BT,c.BT] "m_s"=some (triangles M c)
  carry : ∃ acc, s.regs .real [BS] "b_z"=some acc

theorem init_ready (M : Algebra Ext) (h : Call) (c : Config) (p : Geometry.Program h) (s : State Ext) :
    Ready M h c p (initial M h c p s) := by
  refine ⟨?_,?_,?_,?_,?_,?_⟩
  all_goals simp [initial]

theorem bind_ready (M : Algebra Ext) (h : Call) (c : Config) (p : Geometry.Program h) (q : Nat) (s : State Ext)
    (hr : Ready M h c p s) : Ready M h c p (s.setReg "i_t" .int [] (fun _=>(q:Int))) := by
  rcases hr with ⟨hb,hh,hs,hj,hm,hc⟩
  exact ⟨by simpa using hb,by simpa using hh,by simpa using hs,by simpa using hj,by simpa using hm,by simpa using hc⟩

theorem result_ready (r : Rounding) (plans : Plans) (h : Call) (c : Config) (p : Geometry.Program h) (q : Nat)
    (acc : Values Ext .real [BS]) (u : State Ext) (hr : Ready (model r plans) h c p u) :
    Ready (model r plans) h c p (result r plans h c p.feature p.row q acc u) := by
  refine ⟨?_,?_,?_,?_,?_,?_⟩
  · simp [result,scatter,beforeStore,State.masked_scatter_eq_filter,hr.batch]
  · simp [result,scatter,beforeStore,State.masked_scatter_eq_filter,hr.head]
  · simp [result,scatter,beforeStore,State.masked_scatter_eq_filter,hr.mask]
  · simp [result,scatter,beforeStore,State.masked_scatter_eq_filter,hr.columns]
  · simp [result,scatter,beforeStore,State.masked_scatter_eq_filter,hr.triangular]
  · simp [result]

theorem result_frame (r : Rounding) (plans : Plans) (h : Call) (c : Config) (positive : 0<c.BT)
    (p : Geometry.Program h) (q : Nat) (hq : q<Geometry.chunks h c)
    (acc : Values Ext .real [BS]) (u : State Ext) :
    FPMemory.Frame h p u (result r plans h c p.feature p.row q acc u) := by
  intro rg off outside
  symm
  unfold result
  change (scatter _ _ _ _ _ _ _ _).mem rg off=u.mem rg off
  unfold scatter
  apply State.masked_scatter_frame
  by_cases e : rg=h.output
  · right
    intro i _ active addr
    apply outside
    have co := Geometry.active_coordinates h c p q i.1.val i.2.1.val active
    have hb := (Geometry.active_iff h c p q i.1.val i.2.1.val (Geometry.chunk_start h c positive q hq)).mp active
    exact ⟨e,q*c.BT+i.1.val,i.2.1,hb.1,hb.2,by simpa only [co.1,co.2] using addr⟩
  · exact Or.inl e

theorem local_iter (r : Rounding) (plans : Plans) (h : Call) (c : Config) (positive : 0<c.BT) (p : Geometry.Program h)
    (q : Nat) (hq : q<Geometry.chunks h c) (s : State Ext) (hr : Ready (model r plans) h c p s)
    (bounds : RegionBounds) (hb : AccessBounds.Bounds h p bounds) :
    ∃ t, (∀ cand,run (model r plans) (code h c cand) (s.setReg "i_t" .int [] (fun _=>(q:Int)))=some t) ∧
      (∀ cand,Safety.traceSafeList (model r plans) bounds (code h c cand) (s.setReg "i_t" .int [] (fun _=>(q:Int)))) ∧
      Ready (model r plans) h c p t ∧ FPMemory.Frame h p s t := by
  let u := s.setReg "i_t" .int [] (fun _=>(q:Int))
  have hu := bind_ready (model r plans) h c p q s hr
  obtain ⟨acc,ha⟩:=hu.carry
  let t := result r plans h c p.feature p.row q acc u
  have ran (cand : Bool) := executes r plans h c p.feature p.row q acc u cand (by simp [u])
    hu.batch hu.head hu.mask hu.columns hu.triangular ha
  have bound := AccessBounds.chunk_bounds h c positive p bounds hb q hq
  refine ⟨t,ran,?_,result_ready r plans h c p q acc u hu,?_⟩
  · intro cand
    unfold code
    exact prefix_safe r plans bounds h c p.feature p.row q acc u (by simp [u])
      hu.batch hu.head hu.mask hu.columns hu.triangular ha
      (fun i active=>(bound i active).1) (fun i active=>(bound i active).2) _ (FPAccess.carry_safe _ _ c cand)
  · exact result_frame r plans h c positive p q hq acc u

theorem loop_complete (r : Rounding) (plans : Plans) (h : Call) (c : Config) (positive : 0<c.BT) (p : Geometry.Program h)
    (q : Nat) (s : State Ext) (hr : Ready (model r plans) h c p s)
    (bounds : RegionBounds) (hb : AccessBounds.Bounds h p bounds) :
    ∃ t, (∀ cand,rangeInt (model r plans) "i_t" (q:Int) (Geometry.chunks h c:Int) 1 (code h c cand) s=some t) ∧
      (∀ cand,Safety.rangeIntSafe (model r plans) bounds "i_t" (q:Int) (Geometry.chunks h c:Int) 1 (code h c cand) s) ∧
      FPMemory.Frame h p s t := by
  by_cases hq : q<Geometry.chunks h c
  · obtain ⟨mid,ran,safe,ready,frame⟩:=local_iter r plans h c positive p q hq s hr bounds hb
    obtain ⟨t,rt,st,ft⟩:=loop_complete r plans h c positive p (q+1) mid ready bounds hb
    refine ⟨t,?_,?_,?_⟩
    · intro cand
      rw [rangeInt]
      simp only [Nat.one_ne_zero,if_false,Int.ofNat_lt,hq,if_true,ran,Option.bind_some]
      simpa only [Int.natCast_add,Int.natCast_one] using rt cand
    · intro cand
      rw [Safety.rangeIntSafe_unfold]
      simp only [Nat.one_ne_zero,if_false,Int.ofNat_lt,hq,if_true,ran]
      exact ⟨safe cand,by simpa only [Int.natCast_add,Int.natCast_one] using st cand⟩
    · intro rg off no
      exact (frame rg off no).trans (ft rg off no)
  · refine ⟨s,?_,?_,fun _ _ _=>rfl⟩
    · intro cand;rw [rangeInt];simp [hq]
    · intro cand;rw [Safety.rangeIntSafe_unfold];simp [hq]
termination_by Geometry.chunks h c-q

#axiomsClean local_iter
#axiomsClean loop_complete
end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
