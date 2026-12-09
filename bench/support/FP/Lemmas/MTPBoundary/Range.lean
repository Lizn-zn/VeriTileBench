import bench.support.FP.Lemmas.MTPBoundary.Counts
import bench.support.FP.Lemmas.MTPBoundary.Source
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.PointwiseScratch

namespace VeriTile.Triton.FP.MTPBoundary
open VeriTile Triton
open VeriTile.Triton.FP.Structural
noncomputable section
set_option maxHeartbeats 3000000

theorem run_range {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (reg : RegName) (body : List ComputeStmt) (limit : Nat)
    (Inv : Nat → State α → Prop)
    (iterate : ∀ cur s, cur<limit → Inv cur s →
      ∃ t, run M body (s.setReg reg .nat [] (fun _=>cur))=some t ∧
        Safety.traceSafeList M bounds body (s.setReg reg .nat [] (fun _=>cur)) ∧
        Inv (cur+1) t ∧ t.mem=s.mem)
    (cur : Nat) (inside : cur≤limit) (s : State α) (ready : Inv cur s) :
    ∃ t, range M reg cur limit 1 body s=some t ∧
      Safety.rangeSafe M bounds reg cur limit 1 body s ∧ Inv limit t ∧ t.mem=s.mem := by
  by_cases h : cur<limit
  · obtain ⟨middle,stepRun,stepSafe,stepReady,frame⟩ := iterate cur s h ready
    obtain ⟨t,ran,safe,final,mem⟩ := run_range M bounds reg body limit Inv iterate (cur+1)
      (by omega) middle stepReady
    refine ⟨t,?_,?_,final,mem.trans frame⟩
    · rw [range.eq_1]
      simp [h,stepRun,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,h,if_true,stepRun]
      exact ⟨stepSafe,safe⟩
  · obtain rfl : cur=limit := by omega
    refine ⟨s,?_,?_,ready,rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by limit-cur
decreasing_by omega

#axiomsClean run_range
end
end VeriTile.Triton.FP.MTPBoundary
