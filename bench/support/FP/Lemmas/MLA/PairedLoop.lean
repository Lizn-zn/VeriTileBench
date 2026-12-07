import bench.support.FP.Lemmas.StableTopK.Trace
namespace VeriTile.Triton.FP.FA4NativeNorm
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

theorem paired_range {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (idx : RegName) (limit : Nat) (codeA codeB : List ComputeStmt)
    (relation : Nat → State α → State α → Prop)
    (advance : ∀ counter s t, counter<limit → relation counter s t →
      ∃ a b, Trace M bounds codeA (s.setReg idx .nat [] (fun _=>counter)) a ∧
        Trace M bounds codeB (t.setReg idx .nat [] (fun _=>counter)) b ∧
        relation (counter+1) a b)
    (counter : Nat) (within : counter≤limit) (s t : State α) (ready : relation counter s t) :
    ∃ a b, range M idx counter limit 1 codeA s=some a ∧
      range M idx counter limit 1 codeB t=some b ∧
      Safety.rangeSafe M bounds idx counter limit 1 codeA s ∧
      Safety.rangeSafe M bounds idx counter limit 1 codeB t ∧
      relation limit a b := by
  by_cases active : counter<limit
  · obtain ⟨a,b,left,right,paired⟩ := advance counter s t active ready
    obtain ⟨a',b',leftRun,rightRun,leftSafe,rightSafe,valid⟩ :=
      paired_range M bounds idx limit codeA codeB relation advance (counter+1) (by omega) a b paired
    refine ⟨a',b',?_,?_,?_,?_,valid⟩
    · rw [range.eq_1]
      simp [active,left.ran,leftRun]
    · rw [range.eq_1]
      simp [active,right.ran,rightRun]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,left.ran]
      exact ⟨left.safe,leftSafe⟩
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,right.ran]
      exact ⟨right.safe,rightSafe⟩
  · have stopped : counter=limit := by omega
    subst counter
    refine ⟨s,t,?_,?_,?_,?_,ready⟩
    all_goals first | (rw [range.eq_1]; simp) | (rw [Safety.rangeSafe.eq_1]; simp)
termination_by limit-counter
decreasing_by omega

theorem paired_loop {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (idx : RegName) (limit : Nat) (left right : List ComputeStmt)
    (relation : Nat → State α → State α → Prop)
    (advance : ∀ counter s t, counter<limit → relation counter s t →
      ∃ a b, Trace M bounds left (s.setReg idx .nat [] (fun _=>counter)) a ∧
        Trace M bounds right (t.setReg idx .nat [] (fun _=>counter)) b ∧
        relation (counter+1) a b)
    (s t : State α) (ready : relation 0 s t) :
    ∃ a b, Trace M bounds [.forRangeDyn idx (.constNat 0) (.constNat limit) (.constNat 1) left] s a ∧
      Trace M bounds [.forRangeDyn idx (.constNat 0) (.constNat limit) (.constNat 1) right] t b ∧
      relation limit a b := by
  obtain ⟨a,b,ranA,ranB,safeA,safeB,valid⟩ :=
    paired_range M bounds idx limit left right relation advance 0 (Nat.zero_le _) s t ready
  exact ⟨a,b,Trace.rangeStmt ranA safeA,Trace.rangeStmt ranB safeB,valid⟩

#axiomsClean paired_range
#axiomsClean paired_loop
end
end VeriTile.Triton.FP.FA4NativeNorm
