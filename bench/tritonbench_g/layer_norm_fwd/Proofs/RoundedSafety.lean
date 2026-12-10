import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedPhases
import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedSafetyPrefix
import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedSafetyStreams
import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedSafetyTail

namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwd
open TypedSource
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 18000

theorem actual_safe (rnd : Rounding) (plans : Plans)
    (f : Flags) (r : Regions) (stride : Strides) (M N : Nat)
    (eps p : ℝ) (block : Nat) (hb : Random.ArangeSizeDomain block) (s : State Ext)
    (bounds : RegionBounds) (access : FlatDomain.RowBounds f r stride M N (s.pids 0) bounds) :
    TraceSafe (model rnd plans) bounds (repaired f r stride M N eps p block hb) s := by
  let A:=model rnd plans
  let cp:=cmp rnd plans
  obtain ⟨s₁,h₁,hr₁⟩:=prefix_success A f r stride M N eps p block hb s
  obtain ⟨s₂,h₂,hr₂⟩:=firstStream_success A cp f r stride M N eps p block hb (s.pids 0) s₁ hr₁
  obtain ⟨s₃,h₃,hr₃⟩:=secondInput_success A cp f r stride M N eps p block hb (s.pids 0) s₂ hr₂
  obtain ⟨s₄,h₄,hr₄⟩:=residual_success A f r stride M N eps p block hb (s.pids 0) s₃ hr₃
  obtain ⟨s₅,h₅,hr₅⟩:=normalization_success A f r stride M N eps p block hb (s.pids 0) s₄ hr₄
  have e₁ := (prefix_run rnd plans f r stride M N eps p block hb s).trans h₁
  have e₂ := (first_run rnd plans f r stride M N eps p block hb s₁).trans h₂
  have e₃ := (second_run rnd plans f r stride M N eps p block hb s₂).trans h₃
  have e₄ := (residual_run rnd plans f r stride M N eps p block hb s₃).trans h₄
  have e₅ := (norm_run rnd plans f r stride M N eps p block hb s₄).trans h₅
  let code:=(repaired f r stride M N eps p block hb).surfaceBody
  change Safety.traceSafeList _ _ code s
  rw [←List.take_append_drop 10 code]
  apply IOSafety.append_after _ _ _ _ s s₁ (RoundedSafety.prefix_safe rnd plans f r stride M N eps p block hb s bounds access) e₁
  rw [←List.take_append_drop 2 (code.drop 10)]
  apply IOSafety.append_after _ _ _ _ s₁ s₂ (RoundedSafety.firstStream_safe rnd plans f r stride M N eps p block hb (s.pids 0) s₁ hr₁ bounds access) e₂
  simp only [List.drop_drop,Nat.reduceAdd]
  rw [←List.take_append_drop 1 (code.drop 12)]
  apply IOSafety.append_after _ _ _ _ s₂ s₃ (RoundedSafety.secondInput_safe rnd plans f r stride M N eps p block hb (s.pids 0) s₂ hr₂ bounds access) e₃
  simp only [List.drop_drop,Nat.reduceAdd]
  rw [←List.take_append_drop 2 (code.drop 13)]
  apply IOSafety.append_after _ _ _ _ s₃ s₄ (RoundedSafety.residual_safe rnd plans f r stride M N eps p block hb (s.pids 0) s₃ hr₃ bounds access) e₄
  simp only [List.drop_drop,Nat.reduceAdd]
  rw [←List.take_append_drop 3 (code.drop 15)]
  apply IOSafety.append_after _ _ _ _ s₄ s₅ (RoundedSafety.normalization_safe rnd plans f r stride M N eps p block hb (s.pids 0) s₄ hr₄ bounds access) e₅
  simpa only [List.drop_drop,Nat.reduceAdd] using
    RoundedSafety.affine_safe rnd plans f r stride M N eps p block hb (s.pids 0) s₅ hr₅ bounds access

#axiomsClean actual_safe
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
