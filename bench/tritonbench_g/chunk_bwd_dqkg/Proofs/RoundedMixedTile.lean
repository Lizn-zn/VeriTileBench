import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedMixedModel
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed
open Scatter (masked_readback_active)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
def mixed_resultQ (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (r : Fin 64) (e : Fin c.BK) : Ext :=
  W.cast (some .fp32) .real .fp32
    (answerQ W dot c (prepare c s a) (accumulated M dot c (prepare c s a) (valueBlocks c)) (r,e,()))
def mixed_resultK (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (r : Fin 64) (e : Fin c.BK) : Ext :=
  W.cast (some .fp32) .real .fp32
    (answerK W dot c (prepare c s a) (accumulated M dot c (prepare c s a) (valueBlocks c)) (r,e,()))
def mixed_resultG (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (r : Fin 64) : Ext :=
  W.cast (some .fp32) .real .real
    (answerG W dot c (prepare c s a) (accumulated M dot c (prepare c s a) (valueBlocks c)) (r,()))

theorem mixed_tile_q (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (r : Fin 64) (e : Fin c.BK) (h : activeQK c a r e) :
    (mixedFinal M W dot c (prepare c s a)).mem "dq" (qAddress c a r e)=.mk .fp32 (mixed_resultQ M W dot c s a r e) := by
  rw [mixedFinal_memory M W compatible]
  unfold mixedWritten
  rw [writeG_frame W c _ _ _ _ _ (Or.inl (by decide)),writeQK_frame W c _ _ _ _ _ _ (Or.inl (by decide))]
  rw [←q_offset_prepare c s a (r,e,())]
  exact masked_readback_active _ _ _ _ _ (r,e,()) h (q_offset_injective c s a)

theorem mixed_tile_k (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (r : Fin 64) (e : Fin c.BK) (h : activeQK c a r e) :
    (mixedFinal M W dot c (prepare c s a)).mem "dk" (qAddress c a r e)=.mk .fp32 (mixed_resultK M W dot c s a r e) := by
  rw [mixedFinal_memory M W compatible]
  unfold mixedWritten
  rw [writeG_frame W c _ _ _ _ _ (Or.inl (by decide)),←q_offset_prepare c s a (r,e,())]
  exact masked_readback_active _ _ _ _ _ (r,e,()) h (q_offset_injective c s a)

theorem mixed_tile_g (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (r : Fin 64) (h : activeG c a r) :
    (mixedFinal M W dot c (prepare c s a)).mem "dg" (gAddress c a r)=.mk .real (mixed_resultG M W dot c s a r) := by
  rw [mixedFinal_memory M W compatible]
  unfold mixedWritten
  rw [←g_offset_prepare c s a (r,())]
  exact masked_readback_active _ _ _ _ _ (r,()) h (g_offset_injective c s a)

theorem mixed_tile_frame (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c)
    (region : RegionName) (off : Nat) (h : ¬writes c a (region,off)) :
    (mixedFinal M W dot c (prepare c s a)).mem region off=s.mem region off := by
  rw [writes_cases] at h
  rw [mixedFinal_memory M W compatible]
  unfold mixedWritten
  rw [writeG_frame,writeQK_frame,writeQK_frame]
  · rfl
  · by_cases hr : region=("dq" : RegionName)
    · right;intro i hi he;apply h;left;exact ⟨hr,i.1,i.2.1,hi,(q_offset_prepare c s a i).symm.trans he.symm⟩
    · exact Or.inl hr
  · by_cases hr : region=("dk" : RegionName)
    · right;intro i hi he;apply h;right;left;exact ⟨hr,i.1,i.2.1,hi,(q_offset_prepare c s a i).symm.trans he.symm⟩
    · exact Or.inl hr
  · by_cases hr : region=("dg" : RegionName)
    · right;intro i hi he;apply h;right;right;exact ⟨hr,i.1,hi,(g_offset_prepare c s a i).symm.trans he.symm⟩
    · exact Or.inl hr

theorem mixed_results_inputs (M W : Algebra Ext) (dot : Dot Ext) (c : Config) (s t : State Ext)
    (a : CTA c) (h : SameInputs s t) :
    mixed_resultQ M W dot c s a=mixed_resultQ M W dot c t a ∧
    mixed_resultK M W dot c s a=mixed_resultK M W dot c t a ∧
    mixed_resultG M W dot c s a=mixed_resultG M W dot c t a := by
  have hs := values_inputState M dot c (prepare c s a) (valueBlocks c)
  have ht := values_inputState M dot c (prepare c t a) (valueBlocks c)
  have he := inputState_prepare_eq c s t a h
  have ha : accumulated M dot c (prepare c s a) (valueBlocks c)=accumulated M dot c (prepare c t a) (valueBlocks c) :=
    hs.symm.trans ((congrArg (fun u=>accumulated M dot c u (valueBlocks c)) he).trans ht)
  have hq := (answer_inputState W dot c (prepare c s a) (accumulated M dot c (prepare c s a) (valueBlocks c))).1
  have hk := (answer_inputState W dot c (prepare c s a) (accumulated M dot c (prepare c s a) (valueBlocks c))).2.1
  have hg := (answer_inputState W dot c (prepare c s a) (accumulated M dot c (prepare c s a) (valueBlocks c))).2.2
  rw [he,ha] at hq hk hg
  rw [(answer_inputState W dot c (prepare c t a) _).1] at hq
  rw [(answer_inputState W dot c (prepare c t a) _).2.1] at hk
  rw [(answer_inputState W dot c (prepare c t a) _).2.2] at hg
  exact ⟨by unfold mixed_resultQ;rw [ha,←hq],by unfold mixed_resultK;rw [ha,←hk],by unfold mixed_resultG;rw [ha,←hg]⟩

theorem mixed_tile_inputs (M W : Algebra Ext) (compatible : Compatible M W) (dot : Dot Ext) (c : Config) (s : State Ext) (a : CTA c) :
    SameInputs (mixedFinal M W dot c (prepare c s a)) s := by
  intro region hr
  funext off
  exact mixed_tile_frame M W compatible dot c s a region off (input_unwritten c a region off hr)

#axiomsClean mixed_tile_q
#axiomsClean mixed_tile_k
#axiomsClean mixed_tile_g
#axiomsClean mixed_tile_frame
#axiomsClean mixed_results_inputs
#axiomsClean mixed_tile_inputs
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
