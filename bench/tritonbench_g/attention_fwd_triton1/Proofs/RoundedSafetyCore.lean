import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedControl
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def StepSafeMap (r : Rounding) (p : Plans) (st : ComputeStmt) : Prop :=
  ∀ b (s : State (Term Ext)),Safety.stepSafe algebra b st s→Safety.stepSafe (model r p) b st (S r p s)

def ListSafeMap (r : Rounding) (p : Plans) (code : List ComputeStmt) : Prop :=
  ∀ b (s : State (Term Ext)),Safety.traceSafeList algebra b code s→Safety.traceSafeList (model r p) b code (S r p s)

theorem cons_safe_map (r : Rounding) (p : Plans) (st : ComputeStmt) (rest : List ComputeStmt)
    (hm : StepMap r p st) (hs : StepSafeMap r p st) (tail : ListSafeMap r p rest) : ListSafeMap r p (st::rest) := by
  intro b s h
  rw [Safety.traceSafeList_cons] at h ⊢
  refine ⟨hs b s h.1,?_⟩
  intro t ran
  rw [←hm s] at ran
  cases hr : step algebra st s with
  | none => simp [hr] at ran
  | some u =>
    have eq : t=S r p u := by simpa [hr] using ran.symm
    subst t
    exact tail b u (h.2 u hr)

theorem append_safe_map (r : Rounding) (p : Plans) (a b : List ComputeStmt)
    (hm : ListMap r p a) (ha : ListSafeMap r p a) (hb : ListSafeMap r p b) : ListSafeMap r p (a++b) := by
  intro bounds s h
  rw [Safety.traceSafeList_append] at h ⊢
  refine ⟨ha bounds s h.1,?_⟩
  intro t ran
  rw [←hm s] at ran
  cases hr : run algebra a s with
  | none=>simp [hr] at ran
  | some u=>
    have eq : t=S r p u := by simpa [hr] using ran.symm
    subst t
    exact hb bounds u (h.2 u hr)

#axiomsClean cons_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
