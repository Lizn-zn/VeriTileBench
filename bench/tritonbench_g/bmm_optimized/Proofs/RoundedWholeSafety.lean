import bench.tritonbench_g.bmm_optimized.Proofs.RoundedSafety
import bench.tritonbench_g.bmm_optimized.Proofs.RoundedComplete

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized Source Execution
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem range_rounded_safe (r : Rounding) (plans : Plans) (cfg : Parameters)
    (bounds : RegionName → Nat) (initial current : State Ext) (k : Nat)
    (h : RoundedInvariant r plans cfg initial k current)
    (ha : ∀ q,q < iterations cfg → ∀ i : AIndex cfg,
      (cfg.divM=Bool.true ∨ row cfg initial i.1<cfg.M) ∧
        (cfg.divK=Bool.true ∨ Execution.inner cfg q i.2.1<cfg.K) →
      aOffset cfg initial q i<bounds cfg.A)
    (hb : ∀ q,q < iterations cfg → ∀ i : BIndex cfg,
      (cfg.divK=Bool.true ∨ Execution.inner cfg q i.1<cfg.K) ∧
        (cfg.divN=Bool.true ∨ column cfg initial i.2.1<cfg.N) →
      bOffset cfg initial q i<bounds cfg.B) :
    Safety.rangeSafe (model r plans) bounds "_" k (iterations cfg) 1 (body cfg) current := by
  by_cases active : k < iterations cfg
  · rw [Safety.rangeSafe_unfold,if_neg (by decide),if_pos active]
    have hs:=loop_register r plans cfg initial current k h
    refine ⟨body_rounded_safe r plans cfg bounds initial _ k hs (ha k active) (hb k active),?_⟩
    rw [body_rounded_execution r plans cfg initial _ k hs]
    exact range_rounded_safe r plans cfg bounds initial _ (k+1)
      (body_rounded_invariant r plans cfg initial _ k hs) ha hb
  · rw [Safety.rangeSafe_unfold,if_neg (by decide),if_neg active]
    trivial
termination_by iterations cfg-k
decreasing_by omega

theorem source_rounded_safe (r : Rounding) (plans : Plans) (cfg : Parameters)
    (bounds : RegionName → Nat) (initial : State Ext)
    (ha : ∀ q,q < iterations cfg → ∀ i : AIndex cfg,
      (cfg.divM=Bool.true ∨ row cfg initial i.1<cfg.M) ∧
        (cfg.divK=Bool.true ∨ Execution.inner cfg q i.2.1<cfg.K) →
      aOffset cfg initial q i<bounds cfg.A)
    (hb : ∀ q,q < iterations cfg → ∀ i : BIndex cfg,
      (cfg.divK=Bool.true ∨ Execution.inner cfg q i.1<cfg.K) ∧
        (cfg.divN=Bool.true ∨ column cfg initial i.2.1<cfg.N) →
      bOffset cfg initial q i<bounds cfg.B)
    (ho : ∀ i : CIndex cfg,active cfg initial i → oOffset cfg initial i<bounds cfg.O) :
    FP.Structural.TraceSafe (model r plans) bounds (kernel cfg) initial := by
  unfold FP.Structural.TraceSafe
  rw [source_decomposition,List.append_assoc,Safety.traceSafeList_append]
  refine ⟨prelude_rounded_safe r plans cfg bounds initial,?_⟩
  intro start ran
  have equal : start=preludeResult zeroScalar cfg initial :=
    Option.some.inj (ran.symm.trans (prelude_execution r plans cfg initial))
  subst start
  have hi:=prelude_invariant r plans cfg initial
  obtain ⟨middle,loop,hmid⟩:=loop_rounded_execution r plans cfg initial _ 0 (by omega) hi
  rw [List.singleton_append,Safety.traceSafeList_unfold]
  refine ⟨?_,?_⟩
  · simpa [Safety.stepSafe_unfold,Safety.safeOp_unfold,evalOp_unfold,hi.iterations]
      using range_rounded_safe r plans cfg bounds initial _ 0 hi ha hb
  · simp only [FP.Structural.step,evalOp_unfold,hi.iterations,bind,Option.bind]
    rw [loop]
    exact epilogue_rounded_safe r plans cfg bounds initial middle hmid ho

theorem selected_rounded_safe (r : Rounding) (plans : Plans) (s : Shape) (c : Config)
    (pid : Program) (hp : pid∈programs s c) (bounds : RegionName → Nat)
    (ha : ∀ i,i<s.batch*s.m*s.k → i<bounds "A")
    (hb : ∀ i,i<s.batch*s.k*s.n → i<bounds "B")
    (ho : ∀ i,i<s.size → i<bounds "O") (initial : State Ext) :
    TraceSafe (model r plans) bounds (kernel (parameters s c)) (Bridge.start s c pid initial) := by
  apply source_rounded_safe
  · intro q hq i hm
    exact ha _ (SourceGraph.a_window s c pid hp initial q hq i hm)
  · intro q hq i hm
    exact hb _ (SourceGraph.b_window s c pid hp initial q hq i hm)
  · intro i hm
    have active:=(Bridge.active_exact s c pid hp initial i).mp hm
    rw [Bridge.o_offset]
    exact ho _ (address_bound s _ active)

#axiomsClean range_rounded_safe
#axiomsClean source_rounded_safe
#axiomsClean selected_rounded_safe
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
