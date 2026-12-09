import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtStep
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7800000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def storesWord (mem : RegionName → Nat → Cell Ext) (token : Nat) (word : Ext) : Prop :=
  mem "out" (token*2048)=Cell.mk .bf16 (value16 word)

structure ExpertPlan (M : Algebra Ext) (bounds : RegionName → Nat) where
  body : List ComputeStmt
  policy : Nat → Nat → Ext
  initial : ∀ token, policy token 0=zero16
  iteration : ∀ token slot, token<16 → slot<6 → ∀ s : State Ext, DispatchReady Bool.false s →
    s.regs .nat [] "token"=some (fun _=>token) → storesWord s.mem token (policy token slot) →
    ∃ t, run M body (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList M bounds body (s.setReg "slot" .nat [] (fun _=>slot)) ∧
      DispatchReady Bool.false t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      storesWord t.mem token (policy token (slot+1)) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i

def ExpertPlan.tokenCode {M : Algebra Ext} {b : RegionName → Nat} (p : ExpertPlan M b) : List ComputeStmt :=
  [.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) p.body]

def ExpertPlan.launch {M : Algebra Ext} {b : RegionName → Nat} (p : ExpertPlan M b) : ComputeStmt :=
  .forRangeDyn "token" (.constNat 0) (.constNat 16) (.constNat 1) p.tokenCode

theorem slots_run (M : Algebra Ext) (bounds : RegionName → Nat) (plan : ExpertPlan M bounds)
    (token slot : Nat) (tokenInside : token<16) (limit : slot≤6) (s : State Ext)
    (ready : DispatchReady Bool.false s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (previous : storesWord s.mem token (plan.policy token slot)) :
    ∃ t, range M "slot" slot 6 1 plan.body s=some t ∧ Safety.rangeSafe M bounds "slot" slot 6 1 plan.body s ∧
      DispatchReady Bool.false t ∧ storesWord t.mem token (plan.policy token 6) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  by_cases inside : slot<6
  · obtain ⟨mid,step,safe,retained,tokenRetained,more,frame⟩ :=
      plan.iteration token slot tokenInside inside s ready tokenReg previous
    obtain ⟨last,runTail,safeTail,result,word,tailFrame⟩ := slots_run M bounds plan
      token (slot+1) tokenInside (by omega) mid retained tokenRetained more
    refine ⟨last,?_,?_,result,word,fun r i h=>(tailFrame r i h).trans (frame r i h)⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,bind,Option.bind,step,runTail]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step]
      exact ⟨safe,safeTail⟩
  · have eq : slot=6 := by omega
    subst slot
    refine ⟨s,?_,?_,ready,previous,fun _ _ _=>rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 6-slot
decreasing_by omega

theorem tokens_run (M : Algebra Ext) (bounds : RegionName → Nat) (plan : ExpertPlan M bounds)
    (token : Nat) (limit : token≤16) (s : State Ext) (ready : DispatchReady Bool.false s)
    (untouched : ∀ j, token≤j → j<16 → storesWord s.mem j zero16)
    (earlier : ∀ j, j<token → storesWord s.mem j (plan.policy j 6)) :
    ∃ t, range M "token" token 16 1 plan.tokenCode s=some t ∧
      Safety.rangeSafe M bounds "token" token 16 1 plan.tokenCode s ∧
      DispatchReady Bool.false t ∧ ∀ j, j<16 → storesWord t.mem j (plan.policy j 6) := by
  by_cases active : token<16
  · let seed := s.setReg "token" .nat [] (fun _=>token)
    have tokenReg : seed.regs .nat [] "token"=some (fun _=>token) := by simp [seed,State.setReg]
    have zero : storesWord seed.mem token (plan.policy token 0) := by
      rw [plan.initial token]
      exact untouched token (Nat.le_refl _) active
    obtain ⟨mid,ran,safe,surviving,word,frame⟩ := slots_run M bounds plan
      token 0 active (by decide) seed (token_dispatch Bool.false s ready token) tokenReg zero
    have noOther (j : Nat) (next : token+1≤j) (bound : j<16) : storesWord mid.mem j zero16 := by
      have outside (p : Fin 2048) : j*2048≠token*2048+p.val := by have h:=p.isLt; omega
      exact (frame "out" _ (Or.inr outside)).trans (untouched j (by omega) bound)
    have good (j : Nat) (before : j<token+1) : storesWord mid.mem j (plan.policy j 6) := by
      by_cases same : j=token
      · subst j
        exact word
      · have outside (p : Fin 2048) : j*2048≠token*2048+p.val := by have hp:=p.isLt; omega
        exact (frame "out" _ (Or.inr outside)).trans (earlier j (by omega))
    have oneToken : run M plan.tokenCode seed=some mid := by
      unfold ExpertPlan.tokenCode
      simp only [run,step,evalOp_unfold,bind,Option.bind,ran]
    have oneSafe : Safety.traceSafeList M bounds plan.tokenCode seed := by
      rw [ExpertPlan.tokenCode,Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro _ _
        simp [Safety.traceSafeList]
    dsimp only [seed] at oneToken oneSafe
    obtain ⟨t,remaining,safeTail,result,output⟩ := tokens_run M bounds plan
      (token+1) (by omega) mid surviving noOther good
    refine ⟨t,?_,?_,result,output⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,bind,Option.bind,oneToken,remaining]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,oneToken]
      exact ⟨oneSafe,safeTail⟩
  · have eq : token=16 := by omega
    subst token
    refine ⟨s,?_,?_,ready,earlier⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 16-token
decreasing_by omega

theorem run_plan (M : Algebra Ext) (bounds : RegionName → Nat) (plan : ExpertPlan M bounds)
    (s : State Ext) (ready : DispatchReady Bool.false s)
    (zeros : ∀ j, j<16 → storesWord s.mem j zero16) :
    ∃ t, run M [plan.launch] s=some t ∧ Safety.traceSafeList M bounds [plan.launch] s ∧
      DispatchReady Bool.false t ∧ ∀ j, j<16 → storesWord t.mem j (plan.policy j 6) := by
  obtain ⟨t,ran,safe,retained,word⟩ := tokens_run M bounds plan 0 (by decide) s ready
    (fun j _ hj=>zeros j hj) (fun _ h=>False.elim (Nat.not_lt_zero _ h))
  refine ⟨t,?_,?_,retained,word⟩
  · rw [ExpertPlan.launch]
    simp only [run,step,evalOp_unfold,bind,Option.bind,ran]
  · rw [ExpertPlan.launch,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
    · intro _ _
      simp [Safety.traceSafeList]


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
