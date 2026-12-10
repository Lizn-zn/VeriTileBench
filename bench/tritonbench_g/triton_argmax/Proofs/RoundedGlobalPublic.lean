import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalSecond
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000

theorem completeGlobal (g : GlobalCall) (R : Rules) : originalGlobal g ≡[R] candidateGlobal g := by
  apply RoundedKernelPair.of_equivalent R (p:=originalGlobal g) (q:=candidateGlobal g) rfl
  intro rd ok plans vals adm std bounds hb initial cells xs hx ys hy
  obtain ⟨positive,midPos,active,init⟩:=adm
  have input (i : Nat) (hi : i<g.config.size) : i<bounds BoundSource.X := hb.2.1 (0:Fin 2) (⟨i,hi⟩,()) trivial
  have values (i : Nat) (hi : i<g.config.blocks) : i<bounds BoundSource.V := hb.2.2.2 (0:Fin 2) (⟨i,hi⟩,()) trivial
  have indices (i : Nat) (hi : i<g.config.blocks) : i<bounds (Region.cast BoundSource.I) := hb.2.2.2 (1:Fin 2) (⟨i,hi⟩,()) trivial
  have window : g.config.midBlock≤bounds (Region.cast BoundSource.I) := by
    by_contra hh
    have hi : bounds (Region.cast BoundSource.I)<g.config.midBlock:=by omega
    have bad := hb.2.1 (1:Fin 2) (⟨bounds (Region.cast BoundSource.I),hi⟩,()) trivial
    exact (Nat.lt_irrefl _ bad)
  have output : 0<bounds (Region.cast BoundSource.O) := hb.2.2.1 (0:Fin 1) (0,()) trivial
  have bounded : boundedInput initial g.config.size := by
    intro i hi
    obtain ⟨x,hx,hbound⟩ := std (0:Fin 2) (⟨i,hi⟩,()) trivial
    have cell := cells (0:Fin 2) (⟨i,hi⟩,()) trivial
    change initial.mem BoundSource.X i=Cell.mk .real (vals (0:Fin 2) (⟨i,hi⟩,())) at cell
    refine ⟨x,?_,?_⟩
    · rw [cell]; exact hx
    · norm_num [standardBound] at hbound ⊢; exact hbound
  obtain ⟨left,lp,lx⟩ := serial_global rd plans g Bool.false xs hx
  obtain ⟨right,rp,ry⟩ := serial_global rd plans g Bool.true ys hy
  have valid (work : List Nat) (perm : work.Perm (List.range g.config.blocks)) : ∀ pid∈work,pid*g.config.block<g.config.size :=
    fun pid member=>active pid (List.mem_range.mp (perm.subset member))
  obtain ⟨a,ar,av,af⟩:=grid_exec rd plans g Bool.false positive left (valid left lp) initial bounded
  obtain ⟨b,br,bv,bf⟩:=grid_exec rd plans g Bool.true positive right (valid right rp) initial bounded
  have sameMem : a.mem=b.mem := by
    funext reg off
    by_cases hit : ∃ pid∈left,writes pid reg off
    · obtain ⟨pid,hp,hw⟩:=hit
      rw [av pid hp reg off hw,bv pid (rp.mem_iff.mpr (lp.mem_iff.mp hp)) reg off hw]
    · rw [af reg off (fun pid hp hw=>hit ⟨pid,hp,hw⟩),bf reg off (fun pid hp hw=>hit ⟨pid,lp.mem_iff.mpr (rp.mem_iff.mp hp),hw⟩)]
  obtain ⟨u,ur,um⟩:=second_run rd plans g a midPos
  obtain ⟨v,vr,vm⟩:=second_run rd plans g b midPos
  have finalSame : u.mem=v.mem := um.trans ((second_memory rd plans g a b midPos sameMem).trans vm.symm)
  have gs (work : List Nat) (perm : work.Perm (List.range g.config.blocks)) (cand : Bool) :
      ScheduleSafe bounds (work.map (firstJob rd plans g cand)) initial :=
    grid_safe rd plans g cand positive work (valid work perm) initial initial bounded rfl bounds input
      (fun i hi=>values i (List.mem_range.mp (perm.subset hi))) (fun i hi=>indices i (List.mem_range.mp (perm.subset hi)))
  have safe2 (s : State Ext) : ScheduleSafe bounds [stageTwo rd plans g] s := by
    rw [scheduleSafe_singleton]
    exact second_safe rd plans g s midPos bounds values window output
  have frame (work : List Nat) (perm : work.Perm (List.range g.config.blocks)) (s t : State Ext)
      (fm : ∀ reg off,(∀ pid∈work,¬writes pid reg off)→s.mem reg off=initial.mem reg off)
      (tm : t.mem=(secondWritten rd plans g s midPos).mem) : (globalIO g).Frame vals initial t := by
    intro reg off outside
    rw [tm,secondWritten,State.write_other]
    · apply fm
      intro pid hp hw
      obtain ⟨hr,rfl⟩:=hw
      have m := List.mem_range.mp (perm.subset hp)
      rcases hr with eq|eq
      · exact (outside.2 (0:Fin 2) (⟨off,m⟩,()) trivial).elim (fun ne=>ne eq) (fun ne=>ne rfl)
      · exact (outside.2 (1:Fin 2) (⟨off,m⟩,()) trivial).elim (fun ne=>ne eq) (fun ne=>ne rfl)
    · exact outside.1 (0:Fin 1) (0,()) trivial
  rw [lx,ry]
  refine ⟨?_,?_,u,v,?_,?_,?_,frame left lp a u af um,frame right rp b v bf vm⟩
  · rw [scheduleSafe_append]
    refine ⟨gs left lp Bool.false,?_⟩
    intro t ran; exact safe2 t
  · rw [scheduleSafe_append]
    refine ⟨gs right rp Bool.true,?_⟩
    intro t ran; exact safe2 t
  · rw [runSchedule_append,ar,Option.bind_some,runSchedule_singleton];exact ur
  · rw [runSchedule_append,br,Option.bind_some,runSchedule_singleton];exact vr
  · intro o j live; unfold outputCell; rw [finalSame]
#axiomsClean completeGlobal
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
