import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedMixedTile
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed
open Scatter (masked_readback_active)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
def mixedGrid (M W : Algebra Ext) (dot : Dot Ext) (c : Config) : List (CTA c) → State Ext → Option (State Ext)
  | [],s => some s
  | a::rest,s => mixedGrid M W dot c rest (mixedFinal M W dot c (prepare c s a))

/-- Whole execution in arbitrary CTA-list order. The proof derives unchanged
input reads from each predecessor's exact frame, then preserves outputs from
other CTAs using address uniqueness. Repeated CTAs also compute the same value. -/
theorem mixed_grid_exists (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (order : List (CTA c)) (s : State Ext) :
    ∃ final, mixedGrid M W dot c order s = some final ∧
      (∀ a ∈ order, ∀ r e, activeQK c a r e → final.mem "dq" (qAddress c a r e) =
        .mk .fp32 (mixed_resultQ M W dot c s a r e)) ∧
      (∀ a ∈ order, ∀ r e, activeQK c a r e → final.mem "dk" (qAddress c a r e) =
        .mk .fp32 (mixed_resultK M W dot c s a r e)) ∧
      (∀ a ∈ order, ∀ r, activeG c a r → final.mem "dg" (gAddress c a r) =
        .mk .real (mixed_resultG M W dot c s a r)) ∧
      (∀ region off,¬gridWrites c order (region,off) → final.mem region off=s.mem region off) := by
  classical
  induction order generalizing s with
  | nil =>
    exact ⟨s,rfl,by simp,by simp,by simp,by intro r o _; rfl⟩
  | cons a rest ih =>
    let t := mixedFinal M W dot c (prepare c s a)
    have hq := mixed_tile_q M W compatible dot c s a
    have hk := mixed_tile_k M W compatible dot c s a
    have hg := mixed_tile_g M W compatible dot c s a
    have hf := mixed_tile_frame M W compatible dot c s a
    obtain ⟨final,hrun,fq,fk,fg,ff⟩ := ih t
    have hin (b : CTA c) := mixed_results_inputs M W dot c t s b (mixed_tile_inputs M W compatible dot c s a)
    refine ⟨final,?_,?_,?_,?_,?_⟩
    · exact hrun
    · intro b hb r e ha
      by_cases hbr : b ∈ rest
      · simpa only [(hin b).1] using fq b hbr r e ha
      · have hba : b = a := (List.mem_cons.mp hb).resolve_right hbr
        subst b
        have hw : writes c a ("dq",qAddress c a r e) :=
          (writes_cases c a _ _).2 (Or.inl ⟨rfl,r,e,ha,rfl⟩)
        exact (ff _ _ (unwritten_by_others c a rest hbr _ _ hw)).trans (hq r e ha)
    · intro b hb r e ha
      by_cases hbr : b ∈ rest
      · simpa only [(hin b).2.1] using fk b hbr r e ha
      · have hba : b = a := (List.mem_cons.mp hb).resolve_right hbr
        subst b
        have hw : writes c a ("dk",qAddress c a r e) :=
          (writes_cases c a _ _).2 (Or.inr (Or.inl ⟨rfl,r,e,ha,rfl⟩))
        exact (ff _ _ (unwritten_by_others c a rest hbr _ _ hw)).trans (hk r e ha)
    · intro b hb r ha
      by_cases hbr : b ∈ rest
      · simpa only [(hin b).2.2] using fg b hbr r ha
      · have hba : b = a := (List.mem_cons.mp hb).resolve_right hbr
        subst b
        have hw : writes c a ("dg",gAddress c a r) :=
          (writes_cases c a _ _).2 (Or.inr (Or.inr ⟨rfl,r,ha,rfl⟩))
        exact (ff _ _ (unwritten_by_others c a rest hbr _ _ hw)).trans (hg r ha)
    · intro region off hm
      have hma : ¬writes c a (region,off) := fun h => hm ⟨a,by simp,h⟩
      have hmr : ¬gridWrites c rest (region,off) := by
        rintro ⟨b,hb,hw⟩
        exact hm ⟨b,List.mem_cons_of_mem a hb,hw⟩
      exact (ff region off hmr).trans (hf region off hma)

def mixed_expectedQ (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (h : Fin c.heads) (t : Fin c.T) (e : Fin c.K) : Ext :=
  mixed_resultQ M W dot c s (qOwner c h t e) (rowLane t.val) (keyLane c e.val)
def mixed_expectedK (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (h : Fin c.heads) (t : Fin c.T) (e : Fin c.K) : Ext :=
  mixed_resultK M W dot c s (qOwner c h t e) (rowLane t.val) (keyLane c e.val)
def mixed_expectedG (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (k : Fin c.NK) (h : Fin c.heads) (t : Fin c.T) : Ext :=
  mixed_resultG M W dot c s (gOwner c k h t) (rowLane t.val)

/-- Every logical returned cell is covered, including short time/key/value
tiles. Empty grids execute no kernel and leave memory unchanged. -/
theorem mixed_whole_result (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (s : State Ext) (order : List (CTA c))
    (horder : order.Perm (allCTAs c)) :
    ∃ final, mixedGrid M W dot c order s = some final ∧
      (∀ h t e, final.mem "dq" ((h.val*c.T+t.val)*c.K+e.val) = .mk .fp32 (mixed_expectedQ M W dot c s h t e)) ∧
      (∀ h t e, final.mem "dk" ((h.val*c.T+t.val)*c.K+e.val) = .mk .fp32 (mixed_expectedK M W dot c s h t e)) ∧
      (∀ k h t, final.mem "dg" ((k.val*c.heads+h.val)*c.T+t.val) = .mk .real (mixed_expectedG M W dot c s k h t)) ∧
      (∀ region off,¬gridWrites c (allCTAs c) (region,off) → final.mem region off=s.mem region off) := by
  obtain ⟨final,he,hq,hk,hg,hf⟩ := mixed_grid_exists M W compatible dot c order s
  have hm (a : CTA c) : a ∈ order := horder.mem_iff.mpr (mem_allCTAs c a)
  refine ⟨final,he,?_,?_,?_,?_⟩
  · intro h t e
    simpa only [q_owner_address,mixed_expectedQ] using
      hq (qOwner c h t e) (hm _) (rowLane t.val) (keyLane c e.val) (q_owner_active c h t e)
  · intro h t e
    simpa only [q_owner_address,mixed_expectedK] using
      hk (qOwner c h t e) (hm _) (rowLane t.val) (keyLane c e.val) (q_owner_active c h t e)
  · intro k h t
    simpa only [g_owner_address,mixed_expectedG] using
      hg (gOwner c k h t) (hm _) (rowLane t.val) (g_owner_active c k h t)
  · intro region off hn
    apply hf region off
    rintro ⟨a,_,ha⟩
    exact hn ⟨a,mem_allCTAs c a,ha⟩

#axiomsClean mixed_grid_exists
#axiomsClean mixed_whole_result
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
