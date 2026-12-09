import bench.pretrain_kernels.tasks.local_permute.Proofs.FP.Words

namespace VeriTile.Triton.FP.PermutePair
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

theorem verifyLoop {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (loopVariable : RegName) (limit : Nat) (body : List ComputeStmt)
    (invariant : State α → Prop)
    (next : ∀ cursor s, cursor<limit → invariant s →
      ∃ out, Trace M bounds body (s.setReg loopVariable .nat [] (fun _=>cursor)) out ∧
             invariant out ∧ out.mem=s.mem)
    (cursor : Nat) (within : cursor≤limit) (s : State α) (ready : invariant s) :
    ∃ out, range M loopVariable cursor limit 1 body s=some out ∧
      Safety.rangeSafe M bounds loopVariable cursor limit 1 body s ∧ invariant out ∧ out.mem=s.mem := by
  by_cases active : cursor<limit
  · obtain ⟨mid,passed,ok,midFrame⟩ := next cursor s active ready
    obtain ⟨out,ran,safe,valid,finalFrame⟩ := verifyLoop M bounds loopVariable limit body invariant
      next (cursor+1) (by omega) mid ok
    refine ⟨out,?_,?_,valid,finalFrame.trans midFrame⟩
    · rw [range.eq_1]
      simp [active,passed.ran,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,passed.ran]
      exact ⟨passed.safe,safe⟩
  · have atEnd : cursor=limit := by omega
    subst cursor
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,ready,rfl⟩
termination_by limit-cursor
decreasing_by omega

theorem verifiedLoopStmt {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (var : RegName) (limit : Nat) (body : List ComputeStmt) (invariant : State α → Prop)
    (next : ∀ cursor s, cursor<limit → invariant s →
      ∃ out, Trace M bounds body (s.setReg var .nat [] (fun _=>cursor)) out ∧ invariant out ∧ out.mem=s.mem)
    (s : State α) (ready : invariant s) :
    ∃ out, Trace M bounds [.forRangeDyn var (.constNat 0) (.constNat limit) (.constNat 1) body] s out ∧
      invariant out ∧ out.mem=s.mem := by
  obtain ⟨out,run,safe,valid,memory⟩ := verifyLoop M bounds var limit body invariant next 0 (Nat.zero_le _) s ready
  exact ⟨out,Trace.rangeStmt run safe,valid,memory⟩

#axiomsClean verifyLoop
#axiomsClean verifiedLoopStmt
end
end VeriTile.Triton.FP.PermutePair
