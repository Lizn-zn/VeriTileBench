import bench.support.FP.Lemmas.StableTopK.Trace
namespace VeriTile.Triton.FP.FA4Shape
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

theorem verifyWritingLoop {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (loopVariable : RegName) (limit : Nat) (body : List ComputeStmt)
    (invariant : State α → Prop)
    (next : ∀ cursor s, cursor<limit → invariant s →
      ∃ out, Trace M bounds body (s.setReg loopVariable .nat [] (fun _=>cursor)) out ∧
             invariant out)
    (cursor : Nat) (within : cursor≤limit) (s : State α) (ready : invariant s) :
    ∃ out, range M loopVariable cursor limit 1 body s=some out ∧
      Safety.rangeSafe M bounds loopVariable cursor limit 1 body s ∧ invariant out := by
  by_cases active : cursor<limit
  · obtain ⟨mid,passed,ok⟩ := next cursor s active ready
    obtain ⟨out,ran,safe,valid⟩ := verifyWritingLoop M bounds loopVariable limit body invariant
      next (cursor+1) (by omega) mid ok
    refine ⟨out,?_,?_,valid⟩
    · rw [range.eq_1]
      simp [active,passed.ran,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,passed.ran]
      exact ⟨passed.safe,safe⟩
  · have atEnd : cursor=limit := by omega
    subst cursor
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,ready⟩
termination_by limit-cursor
decreasing_by omega

theorem verifiedWritingLoop {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (var : RegName) (limit : Nat) (body : List ComputeStmt) (invariant : State α → Prop)
    (next : ∀ cursor s, cursor<limit → invariant s →
      ∃ out, Trace M bounds body (s.setReg var .nat [] (fun _=>cursor)) out ∧ invariant out)
    (s : State α) (ready : invariant s) :
    ∃ out, Trace M bounds [.forRangeDyn var (.constNat 0) (.constNat limit) (.constNat 1) body] s out ∧
      invariant out := by
  obtain ⟨out,run,safe,valid⟩ := verifyWritingLoop M bounds var limit body invariant next 0 (Nat.zero_le _) s ready
  exact ⟨out,Trace.rangeStmt run safe,valid⟩

#axiomsClean verifyWritingLoop
#axiomsClean verifiedWritingLoop
end
end VeriTile.Triton.FP.FA4Shape
