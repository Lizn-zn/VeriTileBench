import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedPhases
import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedAffine

namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open TypedSource
open VeriTile.Bench.Repairs.LayerNormFwd
open VeriTile.Triton FP.Structural FP.ProfiledRewrite VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.LayerNormFwd
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 10000


theorem ready_prefix_run (rnd : Rounding) (plans : Plans)
    (f : Flags) (r : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ)
    (block : Nat) (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model rnd plans) ((repaired f r stride M N eps p block hb).surfaceBody.take 15) s =
      run (engine (model rnd plans)) ((repaired f r stride M N eps p block hb).surfaceBody.take 15) s := by
  have hcode : (repaired f r stride M N eps p block hb).surfaceBody.take 15=
      stagePrefix f r stride M N eps p block hb ++ firstStream f r stride M N eps p block hb ++
      secondInput f r stride M N eps p block hb ++ TypedSource.residual f r stride M N eps p block hb := rfl
  rw [hcode]
  simp only [run_append,prefix_run,first_run,second_run,residual_run]

def ActualRowPost (rnd : Rounding) (plans : Plans)
    (f : Flags) (r : Regions) (stride : Strides) (M N : Nat)
    (eps p : ℝ) (block row : Nat) (s t : State Ext) : Prop :=
  let A := model rnd plans
  let C := affineModel rnd plans
  let v := combinedValues A (cmp rnd plans) f s r stride M N p row block
  Frame f r stride M N row s t ∧ InputPost A (cmp rnd plans) f r stride M N p block row s t ∧
  (∀ j : TileIndex [block], j.1.val<N →
    t.mem r.y (row*stride.y+j.1.val)=Cell.mk .real
      (affineValue C f.bias (normalizedWith C f.rms (meanValue A N v) (rstdValue A f.rms N eps v) (v j))
        (raw C s r.weight 0 N j.1.val) (raw C s r.bias 0 N j.1.val))) ∧
  (f.w1=Bool.true → ∀ j : TileIndex [block], j.1.val<N →
    t.mem r.y1 (row*stride.y1+j.1.val)=Cell.mk .real
      (affineValue C f.b1 (normalizedWith C f.rms (meanValue A N v) (rstdValue A f.rms N eps v) (v j))
        (raw C s r.weight1 0 N j.1.val) (raw C s r.bias1 0 N j.1.val))) ∧
  t.mem r.rstd row=Cell.mk .real (rstdValue A f.rms N eps v) ∧
  (f.rms=Bool.false → t.mem r.mean row=Cell.mk .real (meanValue A N v))

theorem actual_row_post (rnd : Rounding) (plans : Plans)
    (f : Flags) (r : Regions) (stride : Strides) (M N : Nat)
    (eps p : ℝ) (block : Nat) (hb : Random.ArangeSizeDomain block) (s : State Ext)
    (hsep : Domain.ReadWriteSeparated f r) (hgeo : NativeGeometry.Geometry f r stride M N)
    (hrow : s.pids 0<M) :
    ∃ t, FP.Structural.exec (model rnd plans) (repaired f r stride M N eps p block hb) s=some t ∧
      ActualRowPost rnd plans f r stride M N eps p block (s.pids 0) s t := by
  let A := model rnd plans
  let C := affineModel rnd plans
  let cp := cmp rnd plans
  have hn := hgeo.outputs
  simp only [List.nodup_cons,List.mem_cons,List.not_mem_nil,not_or,List.nodup_nil,and_true] at hn
  have h01 : r.y ≠ r.y1 := by simp_all [ne_comm]
  have h12 : r.rstd ≠ r.y := by simp_all [ne_comm]
  have h02 : r.rstd ≠ r.y1 := by simp_all [ne_comm]
  have h13 : r.mean ≠ r.y := by simp_all [ne_comm]
  have h03 : r.mean ≠ r.y1 := by simp_all [ne_comm]
  have h23 : r.mean ≠ r.rstd := by simp_all [ne_comm]
  have hkeepnames : ∀ region, region=r.residualOut ∨ region=r.dropoutMask →
      region ≠ r.y ∧ region ≠ r.y1 ∧ region ≠ r.rstd ∧ region ≠ r.mean := by
    intro region hr
    rcases hr with h|h <;> subst region <;> simp_all [ne_comm]
  obtain ⟨u,hu,hru,hfu,hvu,hpu⟩ := input_prefix_post A cp f r stride M N eps p block hb s hsep hrow (by simp_all [ne_comm])
  obtain ⟨v,hv,hrv⟩ := normalization_success A f r stride M N eps p block hb (s.pids 0) u hru
  obtain ⟨t,ht⟩ := affine_success C f r stride M N eps p block hb (s.pids 0) v hrv
  have hfv := normalization_frame A f r stride M N eps p block hb (s.pids 0) u v hru hv
  have hft := affine_frame C f r stride M N eps p block hb (s.pids 0) v t hrv ht
  have hread := (hfu.trans hfv).readsEqual hsep
  obtain ⟨hx,hstd,hm⟩ := normalization_values A f r stride M N eps p block hb (s.pids 0) u v hru _ hvu hv
  have hkeep : ∀ region, region=r.residualOut ∨ region=r.dropoutMask →
      ∀ offset, t.mem region offset=u.mem region offset := by
    intro region hr offset
    rw [affine_preserves C f r stride M N eps p block hb (s.pids 0) v t hrv ht region offset
      (hkeepnames region hr).1
      (fun _ => (hkeepnames region hr).2.1)]
    exact normalization_preserves A f r stride M N eps p block hb (s.pids 0) u v hru hv region offset
      (hkeepnames region hr).2.2.1
      (fun _ => (hkeepnames region hr).2.2.2)
  have hresmem : t.mem r.residualOut=u.mem r.residualOut := funext (hkeep _ (Or.inl rfl))
  have hmaskmem : t.mem r.dropoutMask=u.mem r.dropoutMask := funext (hkeep _ (Or.inr rfl))
  refine ⟨t,?_,hfu.trans (hfv.trans hft),?_,?_,?_,?_,?_⟩
  · have hcode : (repaired f r stride M N eps p block hb).surfaceBody=
        (repaired f r stride M N eps p block hb).surfaceBody.take 15 ++
        normalization f r stride M N eps p block hb ++ affine f r stride M N eps p block hb := rfl
    change run (model rnd plans) (repaired f r stride M N eps p block hb).surfaceBody s=some t
    rw [hcode]
    rw [run_append,run_append,ready_prefix_run rnd plans]
    change ((run (engine A) _ s).bind _).bind _=_
    rw [hu,Option.bind_some,norm_run rnd plans]
    change (run (engine A) _ u).bind _=_
    rw [hv,Option.bind_some,affine_run rnd plans]
    exact ht
  · simpa only [InputPost,hresmem,hmaskmem] using hpu
  · intro j hj
    rw [affine_y_general C f r stride M N eps p block hb (s.pids 0) v t hrv.1 _ hx _ _ hstd hm
      h01 ht j hj]
    rw [affineValue_reads C f r v s hread f.bias r.weight r.bias
      (by simp [Domain.readRegion]) (by intro hf; simp [Domain.readRegion,hf])]
  · intro hw1 j hj
    rw [affine_y1_general C f r stride M N eps p block hb (s.pids 0) v t hrv.1 _ hx _ _ hstd hm hsep hw1 ht j hj]
    rw [affineValue_reads C f r v s hread f.b1 r.weight1 r.bias1
      (by simp [Domain.readRegion,hw1]) (by intro hf; simp [Domain.readRegion,hw1,hf])]
  · rw [affine_preserves C f r stride M N eps p block hb (s.pids 0) v t hrv ht _ _
      h12 (fun _ => h02)]
    exact normalization_rstd_readback A f r stride M N eps p block hb (s.pids 0) u v hru _ hvu hv
  · intro hrms
    rw [affine_preserves C f r stride M N eps p block hb (s.pids 0) v t hrv ht _ _
      h13 (fun _ => h03)]
    exact normalization_mean_readback A f r stride M N eps p block hb (s.pids 0) u v hru _ hvu hrms
      h23 hv

#axiomsClean ready_prefix_run
#axiomsClean actual_row_post
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
