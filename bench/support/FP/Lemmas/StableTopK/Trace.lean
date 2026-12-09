import bench.support.FP.Lemmas.StableTopK.CutCore
namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 5500000
set_option linter.unusedSimpArgs false

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (b : RegionName→Nat)
    (code : List ComputeStmt) (s t : State α) : Prop where
  ran : run M code s=some t
  safe : Safety.traceSafeList M b code s

theorem Trace.concat {α : Type} [Inhabited α] {M : Algebra α} {b : RegionName→Nat}
    {first second : List ComputeStmt} {s middle t : State α}
    (head : Trace M b first s middle) (tail : Trace M b second middle t) :
    Trace M b (first++second) s t := by
  constructor
  · rw [run_append,head.ran]
    exact tail.ran
  · rw [Safety.traceSafeList_append]
    refine ⟨head.safe,?_⟩
    intro initial completed
    have e : initial=middle := Option.some.inj (completed.symm.trans head.ran)
    subst initial
    exact tail.safe

theorem Trace.rangeStmt {α : Type} [Inhabited α] {M : Algebra α} {b : RegionName→Nat}
    {v : RegName} {limit : Nat} {code : List ComputeStmt} {s t : State α}
    (ran : range M v 0 limit 1 code s=some t) (safe : Safety.rangeSafe M b v 0 limit 1 code s) :
    Trace M b [.forRangeDyn v (.constNat 0) (.constNat limit) (.constNat 1) code] s t := by
  constructor
  · simp [run,step,Option.bind,evalOp_unfold,ran]
  · rw [Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,Safety.safeOp.eq_def,evalOp_unfold] using safe
    · intro _ _
      simp

#axiomsClean Trace.concat
#axiomsClean Trace.rangeStmt
end
end VeriTile.Triton.FP.StableTopKScratch
